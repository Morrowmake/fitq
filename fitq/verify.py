# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 2.0 model folder verifier (``fitq verify DIR``).

Verifies:
  1. ``fitq_manifest.json`` canonical JSON, signature, layout-invariant ``weights_sha256``, exact size,
     and ``model.safetensors.index.json`` weight_map parity.
  2. Every ``.safetensors`` shard's 256-byte header/tensor alignment, 16 KiB shard alignment, zero padding spans,
     whole-shard SHA-256, and per-tensor payload SHA-256 (against ``meta.tensor_sha256``).
  3. Whole-manifest SHA-256 sidecar (``fitq_manifest.json.sha256``): checked if present, written or refreshed
     if ``--write-sha256``.
  4. Strict FITQ 2.0 kind & code allow-list (6 kinds: ``packed, plain8, int8row, packedrow, exact, signs``;
     15 codes: ``fq0p5..fq6``; explicit ``meta.names`` required; ``packedrow`` ``d % 32 == 0`` / ``d % 64 == 0``
     for ``V=16`` & zero tail pad bits; refuses legacy FITQ 1.0 codes, retired kinds, and pre-2.0 snapshots).
  5. Finite non-zero normal FP32 linear ``s_row`` scales and finite non-zero FP16 table ``scale`` values.
  6. Native Tensor Parallelism (TP) compatibility computed from stored ``(K, rot_in)``, ``(N, rot_out)``, and ``a8_block_size``.
  7. Model folder completeness: ``config.json`` (including ``quantization_config`` when present) + tokenizer files
     + ``meta.source_files`` byte-exact hashes.

Exits 0 on PASS and 1 on any integrity / conformance failure (never silently skips).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import math
import mmap
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from fitq.budget import memory as mem
from fitq.convert.a8 import a8_block_size_for
from fitq.convert.runtime.atomic import atomic_write_text
from fitq.format import codes as fitq_codes
from fitq.format import header as hx
from fitq.format import reader as hx_reader
from fitq.format.hadamard import (
    TP_COL_SHARDED_SUFFIXES,
    TP_ROW_SHARDED_SUFFIXES,
    is_fused_gate_up_name,
    native_tp_compatibility,
)

VALID_FITQ20_KINDS = frozenset({"packed", "plain8", "int8row", "packedrow", "exact", "signs"})
VALID_FITQ20_CODES = frozenset(fitq_codes.CODES_20.keys())
V2_SNAPSHOTS = frozenset({"2.0-dev", "2.0"})
VALID_VERIFY_SNAPSHOTS = V2_SNAPSHOTS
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


file_sha256 = hx.file_sha256
_file_sha256 = hx.file_sha256


def _parse_sha256_sidecar(path: Path) -> tuple[str, str | None]:
    """Return ``(digest, filename)`` from a ``sha256sum``-style sidecar."""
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


_READER2_CODEC_MOD: Any = None


def _load_reader2_codec() -> Any:
    """Load pure-NumPy ``reader2/fitq_codec.py`` without mutating ``sys.path`` or importing ``torch``."""
    global _READER2_CODEC_MOD
    if _READER2_CODEC_MOD is not None:
        return _READER2_CODEC_MOD
    codec_p = Path(__file__).resolve().parents[1] / "reader2" / "fitq_codec.py"
    if not codec_p.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_fitq_verify_reader2_codec", str(codec_p))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _READER2_CODEC_MOD = mod
    return mod


def _code_q_max(ct: Any) -> int:
    fam_max = {"V16_LIN": 3, "V16_TERN": 2, "U4_V8": 15, "Q2": 30, "Q3": 45, "Q4": 60, "SYAV": 255}.get(ct.family, 255)
    if ct.is_split:
        return int(ct.sc * fam_max + ct.delta * ((1 << ct.f_bits) - 1))
    return int(fam_max)


def _sample_decode_via_reader2(
    tensors: dict[str, dict],
    shard_paths: list[Path],
    shard_st_headers: list[dict | None],
    shard_data_offsets: list[int],
) -> tuple[int, list[str]]:
    """Deterministically decode a small slice of sampled tensors per distinct code using pure-NumPy ``reader2``.

    Confirms valid unpacking, in-range ``q`` values, finite FP32 rotated & unrotated weights, and scale sanity
    without touching ``torch`` or reading full shards.
    """
    r2 = _load_reader2_codec()
    if r2 is None:
        return 0, []

    selected: list[tuple[str, dict]] = []
    seen_packed_codes: set[str] = set()
    seen_packedrow_codes: set[str] = set()
    seen_plain8 = False
    seen_int8row = False

    for name in sorted(tensors):
        rec = tensors[name]
        kind = rec.get("kind")
        if kind == "packed":
            c = str(rec.get("code") or "")
            if c in r2.CODE_TYPES_V2 and c not in seen_packed_codes:
                seen_packed_codes.add(c)
                selected.append((name, rec))
        elif kind == "packedrow":
            c = str(rec.get("code") or "")
            if c in r2.CODE_TYPES_V2 and c not in seen_packedrow_codes:
                seen_packedrow_codes.add(c)
                selected.append((name, rec))
        elif kind == "plain8" and not seen_plain8:
            seen_plain8 = True
            selected.append((name, rec))
        elif kind == "int8row" and not seen_int8row:
            seen_int8row = True
            selected.append((name, rec))

    if not selected:
        return 0, []

    def _read_part_slice(rec_t: dict, pname: str, offset_in_part: int, nbytes: int) -> bytes | None:
        si = rec_t.get("shard")
        if not (isinstance(si, int) and 0 <= si < len(shard_paths)):
            return None
        sp = shard_paths[si]
        st_hdr = shard_st_headers[si]
        if st_hdr is None or not sp.is_file():
            return None
        st_name = (rec_t.get("parts") or {}).get(pname)
        if not isinstance(st_name, str) or st_name not in st_hdr:
            return None
        s0, s1 = int(st_hdr[st_name]["data_offsets"][0]), int(st_hdr[st_name]["data_offsets"][1])
        if offset_in_part < 0 or offset_in_part + nbytes > (s1 - s0):
            return None
        abs_off = int(shard_data_offsets[si]) + s0 + offset_in_part
        with open(sp, "rb") as sf:
            sf.seek(abs_off)
            raw = sf.read(nbytes)
        return raw if len(raw) == nbytes else None

    decoded = 0
    s_errors: list[str] = []
    for name, rec in selected:
        kind = rec.get("kind")
        shape = rec.get("shape") or []
        if not (isinstance(shape, list) and len(shape) == 2 and all(isinstance(x, int) and x > 0 for x in shape)):
            continue
        R, d = int(shape[0]), int(shape[1])
        try:
            if kind == "packed":
                ct = r2.CODE_TYPES_V2[rec["code"]]
                unit = float(rec["unit"])
                rot_in = int(rec.get("rot_in") or 1)
                rot_out = int(rec.get("rot_out") or 1)
                # Decode a small top-left block: 1 rotation block if <= 128, else 1 single 16x16 tile
                can_unrot = (rot_in <= 128 and rot_out <= 128 and R >= rot_out and d >= rot_in)
                n_blk = max(16, rot_out) if can_unrot else 16
                k_blk = max(16, rot_in) if can_unrot else 16
                n_tiles_n = n_blk // 16
                n_tiles_k = k_blk // 16
                total_nt = R // 16
                # input_major layout: [K/16, N/16, W] u32 -> read k_t in 0..n_tiles_k-1, n_t in 0..n_tiles_n-1
                tile_w_bytes = ct.W * 4
                tile_rows: list[np.ndarray] = []
                for nt in range(n_tiles_n):
                    for kt in range(n_tiles_k):
                        t_off = (kt * total_nt + nt) * tile_w_bytes
                        raw_t = _read_part_slice(rec, "streams", t_off, tile_w_bytes)
                        if raw_t is None:
                            raise ValueError("truncated streams tile payload")
                        tile_rows.append(np.frombuffer(raw_t, dtype="<u4").copy())
                words = np.stack(tile_rows, axis=0)
                q_tiles = r2.decode_rings(words, 256, ct)
                q_max = _code_q_max(ct)
                if int(q_tiles.max()) > q_max:
                    raise ValueError(f"decoded q max {int(q_tiles.max())} > valid code max {q_max}")
                q_mat = r2.tiles_to_matrix(q_tiles, n_blk, k_blk)
                raw_sr = _read_part_slice(rec, "s_row", 0, 4 * n_blk)
                if raw_sr is None:
                    raise ValueError("truncated s_row slice")
                s_row = np.frombuffer(raw_sr, dtype="<f4").astype(np.float32)
                if not bool(np.isfinite(s_row).all()) or bool((np.abs(s_row) < hx.FP32_NORMAL_MIN).any()):
                    raise ValueError("non-finite or subnormal s_row in sample slice")
                with np.errstate(over="ignore", invalid="ignore"):
                    wt = r2.q_to_weight(q_mat, ct, unit, s_row)
                if not bool(np.isfinite(wt).all()):
                    raise ValueError("non-finite (NaN/Inf) decoded weight in sample slice (unit/scale overflow)")
                if can_unrot and (rot_in > 1 or rot_out > 1):
                    sig_in_sl = None
                    if rot_in > 1:
                        sname = rec.get("sign_in")
                        srec = tensors.get(sname) if isinstance(sname, str) else None
                        if isinstance(srec, dict):
                            raw_si = _read_part_slice(srec, "bits", 0, 4 * ((k_blk + 31) // 32))
                            if raw_si is None:
                                raise ValueError("truncated sign_in bits slice")
                            sig_in_sl = r2.sign_bits(np.frombuffer(raw_si, dtype=np.uint8), k_blk)
                    sig_out_sl = None
                    if rot_out > 1:
                        raw_so = _read_part_slice(rec, "out_signs", 0, 4 * ((n_blk + 31) // 32))
                        if raw_so is None:
                            raise ValueError("truncated out_signs bits slice")
                        sig_out_sl = r2.sign_bits(np.frombuffer(raw_so, dtype=np.uint8), n_blk)
                    w_orig = r2.unrotate(wt, sig_in_sl, rot_in, sig_out_sl, rot_out)
                    if not bool(np.isfinite(w_orig).all()):
                        raise ValueError("non-finite (NaN/Inf) unrotated weight in sample slice")
                decoded += 1
            elif kind == "packedrow":
                ct = r2.CODE_TYPES_V2[rec["code"]]
                unit = float(rec["unit"])
                rw = r2.row_words(d, ct)
                raw_w = _read_part_slice(rec, "streams", 0, 4 * rw)
                raw_sc = _read_part_slice(rec, "scale", 0, 2)
                if raw_w is None or raw_sc is None:
                    raise ValueError("truncated packedrow sample slice")
                w0 = np.frombuffer(raw_w, dtype="<u4").reshape(1, rw)
                nfull, tail_r = divmod(d, 256)
                if tail_r and not r2.check_ring_pad_bits(w0[:, ct.W * nfull :], tail_r, ct):
                    raise ValueError("non-zero pad bits in packedrow tail ring")
                q0 = r2.packed_rows_q(w0, d, ct)
                if int(q0.max()) > _code_q_max(ct):
                    raise ValueError(f"decoded packedrow q max {int(q0.max())} > valid code max {_code_q_max(ct)}")
                sc0 = r2.f16_bits_to_f32(np.frombuffer(raw_sc, dtype="<u2"))
                wt0 = r2.q_to_weight(q0, ct, unit, sc0)
                if not bool(np.isfinite(wt0).all()):
                    raise ValueError("non-finite (NaN/Inf) decoded packedrow value in sample slice")
                decoded += 1
            elif kind == "plain8":
                n_blk = min(R, 16)
                raw_q = _read_part_slice(rec, "u8", 0, n_blk * d)
                raw_sr = _read_part_slice(rec, "s_row", 0, 4 * n_blk)
                if raw_q is None or raw_sr is None:
                    raise ValueError("truncated plain8 sample slice")
                q_u8 = np.frombuffer(raw_q, dtype=np.uint8).reshape(n_blk, d)
                s_row = np.frombuffer(raw_sr, dtype="<f4").astype(np.float32)
                wt = s_row[:, None] * (q_u8.astype(np.float32) - np.float32(128.0))
                if not bool(np.isfinite(wt).all()):
                    raise ValueError("non-finite (NaN/Inf) decoded plain8 weight in sample slice")
                decoded += 1
            elif kind == "int8row":
                n_blk = min(R, 16)
                raw_q = _read_part_slice(rec, "u8", 0, n_blk * d)
                raw_sc = _read_part_slice(rec, "scale", 0, 2 * n_blk)
                if raw_q is None or raw_sc is None:
                    raise ValueError("truncated int8row sample slice")
                q_u8 = np.frombuffer(raw_q, dtype=np.uint8).reshape(n_blk, d)
                sc = r2.f16_bits_to_f32(np.frombuffer(raw_sc, dtype="<u2"))
                wt = sc[:, None] * (q_u8.astype(np.float32) - np.float32(128.0))
                if not bool(np.isfinite(wt).all()):
                    raise ValueError("non-finite (NaN/Inf) decoded int8row value in sample slice")
                decoded += 1
        except Exception as exc:
            s_errors.append(f"sample decode failed for tensor {name!r} ({kind}): {exc}")

    return decoded, s_errors


def _check_expert_completeness(tensors: dict, names: hx.Names) -> list[str]:
    """Validate that every MoE decoder/MTP layer has contiguous experts 0..E-1 with complete projections."""
    errs: list[str] = []
    experts: dict[int | str, dict[int, dict[str, str]]] = {}
    valid_sets = (
        frozenset({"gate_up", "down"}),
        frozenset({"gate", "up", "down"}),
        frozenset({"up", "down"}),
    )
    for name, e in tensors.items():
        if not isinstance(e, dict) or e.get("kind") == "signs":
            continue
        m = names.expert_re.match(name)
        mt = None if m else names.mtp_expert_re.match(name)
        if not (m or mt):
            continue
        if e.get("kind") not in hx.MATRIX_KINDS:
            errs.append(f"{name}: expert tensor must be packed/plain8, got {e.get('kind')!r}")
            continue
        key: int | str = int(m.group(1)) if m else f"mtp.{int(mt.group(1))}"
        g = m or mt
        assert g is not None
        proj = names.canon_expert_proj(g.group(3))
        slot = experts.setdefault(key, {}).setdefault(int(g.group(2)), {})
        if proj in slot:
            errs.append(f"{name} and {slot[proj]} both map to expert {g.group(2)}.{proj} in layer {key}")
            continue
        slot[proj] = name
    for layer_key, ex in sorted(experts.items(), key=lambda kv: (isinstance(kv[0], str), kv[0])):
        e_ids = sorted(ex)
        if e_ids != list(range(len(ex))):
            errs.append(
                f"layer {layer_key}: experts must be contiguous 0..E-1 (found {len(ex)} experts, max index {e_ids[-1]})"
            )
            continue
        kind_sets = {frozenset(v) for v in ex.values()}
        if len(kind_sets) != 1 or next(iter(kind_sets)) not in valid_sets:
            incomplete = [idx for idx, v in sorted(ex.items()) if frozenset(v) not in valid_sets]
            errs.append(
                f"layer {layer_key}: incomplete expert projections ({len(incomplete)} experts missing gate_up/down, "
                f"e.g. indices {incomplete[:8]})"
            )
    return errs


def _plan_shard_verify_schedule(
    active_shards: list[tuple[int, Path, int, int]],
    n_workers: int,
    *,
    giant_shard_bytes: int = 8 << 30,
) -> tuple[int, list[tuple[int, Path, int, int, int]]]:
    """Schedule multi-shard verification largest-first (LPT) and allocate ``>= 2`` inner hash threads
    for giant shards so ``hash_ranges`` overlaps whole-shard and per-tensor SHA-256 while smaller shards
    finish concurrently."""
    ordered = sorted(active_shards, key=lambda item: (-int(item[2]), int(item[0])))
    n_w = max(1, int(n_workers))
    if len(ordered) <= 1 or n_w <= 1:
        return 1, [(si, sp, sz, doff, n_w) for si, sp, sz, doff in ordered]
    base_shard_workers = min(n_w, len(ordered))
    base_inner = max(1, n_w // base_shard_workers)
    sizes_sorted = sorted(int(item[2]) for item in ordered)
    median_sz = sizes_sorted[len(sizes_sorted) // 2]
    asym_thresh = max(256 << 20, 4 * median_sz) if len(ordered) >= 4 else int(giant_shard_bytes)
    eff_thresh = min(int(giant_shard_bytes), asym_thresh)
    plan: list[tuple[int, Path, int, int, int]] = []
    n_boosted = 0
    for si, sp, sz, doff in ordered:
        inner = max(base_inner, 2) if (int(sz) >= eff_thresh) else base_inner
        inner = min(inner, n_w)
        if inner > base_inner:
            n_boosted += 1
        plan.append((si, sp, sz, doff, inner))
    if n_boosted > 0 and base_inner == 1:
        # LPT submits boosted (inner=2) shards first: active threads = s + min(s, n_boosted) <= n_w.
        shard_workers = max(1, min(len(ordered), n_w - n_boosted if n_boosted <= n_w // 2 else n_w // 2))
    else:
        shard_workers = base_shard_workers
    return shard_workers, plan


def verify_target(
    target: Path | str,
    *,
    write_sha256: bool = False,
    check_payloads: bool = True,
    require_folder_files: bool | None = None,
    allow_trim: bool = False,
    workers: int | None = None,
) -> dict:
    """Verify a FITQ 2.0 model folder (containing ``fitq_manifest.json`` + ``.safetensors`` shards).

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
        try:
            fitq_path = hx.resolve_weights_path(p)
        except hx.HxFormatError as e:
            raise VerifyError(str(e)) from None
        folder = fitq_path.parent
        is_folder = False

    if not fitq_path.is_file():
        raise VerifyError(f"{fitq_path}: FITQ 2.0 manifest not found")

    errors: list[str] = []
    warnings: list[str] = []

    from fitq.format.verified import identity, receipt as scan_receipt
    files = {fitq_path: identity(fitq_path)}
    file_size = fitq_path.stat().st_size
    try:
        _, hdr, raw_text = hx.read_header_text(fitq_path)
    except (hx.HxFormatError, ValueError, OSError) as e:
        raise VerifyError(f"{fitq_path}: unreadable FITQ 2.0 manifest: {e}") from None

    meta = hdr.get("meta") or {}
    tensors = hdr.get("tensors") or {}
    hdr_ver = int(hdr.get("version", 0))
    if hdr_ver != hx.FORMAT_VERSION_20:
        raise VerifyError(
            f"{fitq_path}: unsupported container version {hdr_ver} (FITQ 2.0 requires version 2; "
            f"FITQ 1.0 is archived separately)"
        )
    if not isinstance(tensors, dict) or not tensors:
        raise VerifyError(f"{fitq_path}: manifest contains no tensors")
    if hdr.get("tile_order") != hx.TILE_ORDER_V2:
        errors.append(f"tile_order {hdr.get('tile_order')!r} != expected {hx.TILE_ORDER_V2!r}")

    # 1. Strict FITQ 2.0 manifest, explicit meta.names, forbidden keys & signature checks
    snap = meta.get("snapshot")
    if fitq_codes.is_legacy(meta) or snap not in VALID_VERIFY_SNAPSHOTS:
        errors.append(
            f"unsupported FITQ snapshot {snap!r} (expected one of {sorted(VALID_VERIFY_SNAPSHOTS)}; "
            f"FITQ 1.0 is archived separately)"
        )
    valid_codes = VALID_FITQ20_CODES
    rf: list[str] = []
    try:
        rf = hx.check_required_features(meta, str(fitq_path), version=hdr_ver)
    except hx.HxFormatError as e:
        errors.append(str(e))
    if "sizes" in meta:
        errors.append(f"meta.sizes: forbidden in a FITQ {snap} manifest")
    if "stats" in meta:
        errors.append(f"meta.stats: forbidden in a FITQ {snap} manifest (store in fitq_stats.json)")
    if "final_bpw" in meta and meta["final_bpw"] is not None:
        raw_fbpw = meta["final_bpw"]
        if (
            isinstance(raw_fbpw, bool)
            or not isinstance(raw_fbpw, (int, float))
            or not math.isfinite(float(raw_fbpw))
            or not (0.0 < float(raw_fbpw) <= 8.0)
        ):
            errors.append(f"meta.final_bpw: invalid value {raw_fbpw!r} (expected finite number in (0, 8])")
    try:
        hx.check_partial(meta, tensors, str(fitq_path))
    except hx.HxFormatError as e:
        errors.append(str(e))
    if meta.get("trim") is not None and not allow_trim:
        errors.append(
            f"meta.trim: trimmed engine-check checkpoint ({meta['trim']!r}) is not a complete model"
        )

    names_obj: hx.Names | None = None
    try:
        names_obj = hx.Names.of_meta(meta)
    except hx.HxFormatError as e:
        errors.append(str(e))
    if names_obj is not None:
        errors.extend(_check_expert_completeness(tensors, names_obj))

    shards_meta: list[dict] = []
    try:
        shards_meta = hx.check_shards_meta(meta, tensors, str(fitq_path), required_features=rf, version=hdr_ver)
    except hx.HxFormatError as e:
        errors.append(str(e))

    shard_sizes_actual: list[int] = []
    shard_paths: list[Path] = []
    shard_st_headers: list[dict | None] = []
    shard_data_offsets: list[int] = []
    shard_pad_spans: list[list[tuple[int, int, str]]] = []
    if shards_meta:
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
                    errors.append(f"shard {sm['file']!r}: file size {sz_s} B != manifest declared {sm['bytes']} B")
                if si < len(exp_shard_sizes) and sz_s < exp_shard_sizes[si]:
                    errors.append(
                        f"shard {sm['file']!r}: file size {sz_s} B < format-rule minimum {exp_shard_sizes[si]} B"
                    )
                try:
                    with open(sp, "rb") as sf_hdr:
                        files[sp] = identity(sp, sf_hdr)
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

    try:
        exp_size = hx.expected_size(hdr)
        if file_size != exp_size:
            errors.append(f"manifest size mismatch: actual {file_size} B != expected {exp_size} B")
    except Exception as e:
        errors.append(f"expected_size check failed: {e}")

    try:
        stored_sig, comp_sig = hx.stored_signature10(raw_text)
        if stored_sig != comp_sig:
            errors.append(f"manifest signature mismatch: stored {stored_sig[:16]} != computed {comp_sig[:16]}")
        comp_wsha = hx.header_weights_sha256(hdr, raw_text)
        if meta.get("weights_sha256") != comp_wsha:
            errors.append(
                f"weights_sha256 mismatch: stored {str(meta.get('weights_sha256'))[:16]} != computed {comp_wsha[:16]}"
            )
    except Exception as e:
        errors.append(f"manifest signature check failed: {e}")
        comp_wsha = None

    # 2. Check FITQ 2.0 record invariants, safetensors part specs, and windowed parallel mmap SHA-256 + scales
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

    tensor_jobs_by_shard: dict[int, list[tuple[str, str, list[tuple[str, int, int, bool]], str | None]]] = {}
    gap_spans_by_shard: dict[int, list[tuple[int, int, str]]] = {}
    per_shard_expected_st_keys: dict[int, set[str]] = {}
    expected_weight_map: dict[str, str] = {}
    st_name_owner: dict[str, str] = {}
    for si in range(len(shards_meta)):
        gap_spans_by_shard[si] = list(shard_pad_spans[si])
        tensor_jobs_by_shard[si] = []
        per_shard_expected_st_keys[si] = set()

    eff_snap = snap if snap in VALID_VERIFY_SNAPSHOTS else "2.0"
    for name, e in sorted(tensors.items()):
        kind = e.get("kind")
        kind_s = str(kind or "")
        kind_counts[kind_s] += 1
        s_key = int(e["shard"]) if (hx._int(e.get("shard")) and 0 <= int(e["shard"]) < len(shards_meta)) else -1
        if s_key not in tensor_jobs_by_shard:
            tensor_jobs_by_shard[s_key] = []
            gap_spans_by_shard[s_key] = []
            per_shard_expected_st_keys[s_key] = set()
        if not isinstance(kind, str) or kind in RETIRED_KINDS or kind not in VALID_FITQ20_KINDS:
            errors.append(f"tensor {name!r}: invalid or retired FITQ 2.0 kind {kind!r}")
        else:
            if kind in ("packed", "packedrow"):
                code_raw = e.get("code")
                if not isinstance(code_raw, str) or code_raw not in valid_codes:
                    errors.append(f"tensor {name!r}: invalid or non-string {kind} code {code_raw!r} for FITQ 2.0")
                else:
                    code_counts[code_raw] += 1
            try:
                hx_reader._check_entry(name, e, tensors, eff_snap, legacy=False, version=hdr_ver)
            except (hx.HxFormatError, hx_reader.HxUnknownRecord, KeyError, TypeError, ValueError) as exc:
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
                    want_nm, want_dt, want_sh, want_nb, _ = hx.safetensors_part_spec(name, e, pname, snapshot=eff_snap)
                    if st_name != want_nm or st_ent["dtype"] != want_dt or st_ent["shape"] != want_sh or nbytes != want_nb:
                        errors.append(
                            f"tensor {name!r} part {pname!r} ({st_name!r}): shard has dtype={st_ent['dtype']} "
                            f"shape={st_ent['shape']} bytes={nbytes}, expected dtype={want_dt} shape={want_sh} bytes={want_nb}"
                        )
                except Exception as exc:
                    errors.append(f"tensor {name!r} part {pname!r} ({st_name!r}): part spec validation failed: {exc}")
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

        role_bytes[role] += part_bytes_sum
        want_tsha = tsha_map.get(name) if check_payloads else None
        if check_payloads and name not in tsha_map:
            errors.append(f"tensor {name!r}: missing from meta.tensor_sha256")
        tensor_jobs_by_shard[s_key].append((name, kind_s, part_list, want_tsha))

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

    n_workers = max(1, min(24, os.cpu_count() or 4)) if workers is None else max(1, int(workers))

    def _check_one_tensor(job: tuple[str, str, list[tuple[str, int, int, bool]], str | None], mm_buf, got_sha):
        name, _kind, part_list, want_tsha = job
        t_errors: list[str] = []
        t_scales = 0
        has_nan_inf = False
        has_zero = False
        rec_e = tensors[name]
        with memoryview(mm_buf) as mv:
            for pname, abs_start, nbytes, is_scale in part_list:
                with mv[abs_start : abs_start + nbytes] as buf:
                    if is_scale:
                        is_fp32_scale = _kind in ("packed", "plain8") and pname == "s_row"
                        elem_sz = 4 if is_fp32_scale else 2
                        scale_dt = "<f4" if is_fp32_scale else "<f2"
                        if len(buf) != nbytes or nbytes % elem_sz != 0:
                            t_errors.append(
                                f"tensor {name!r} part {pname!r}: truncated or misaligned "
                                f"{'fp32' if is_fp32_scale else 'fp16'} scale ({len(buf)} B)"
                            )
                        else:
                            arr = np.frombuffer(buf, dtype=scale_dt)
                            t_scales += int(arr.size)
                            for start in range(0, arr.size, 1 << 20):
                                block = arr[start:start+(1 << 20)]
                                if not bool(np.isfinite(block).all()):
                                    has_nan_inf = True
                                if bool((block == 0).any()):
                                    has_zero = True
                                if is_fp32_scale and bool((np.abs(block) < hx.FP32_NORMAL_MIN).any()):
                                    has_zero = True
                                del block
                            del arr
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
                                t_errors.append(f"tensor {name!r} part {pname!r}: non-zero unused sign pad bits")
                    elif _kind == "exact" and pname == "data" and rec_e.get("dtype") == "BOOL" and nbytes > 0:
                        arr_b = np.frombuffer(buf, dtype=np.uint8)
                        if any((arr_b[i:i+(1 << 20)] > 1).any() for i in range(0, nbytes, 1 << 20)):
                            t_errors.append(f"tensor {name!r}: BOOL exact tensor contains byte > 1")
                        del arr_b
                    elif _kind == "packedrow" and pname == "streams":
                        sh_e = rec_e.get("shape") or []
                        cname_e = rec_e.get("code")
                        if (isinstance(sh_e, list) and len(sh_e) == 2
                                and hx._int(sh_e[0]) and sh_e[0] > 0
                                and hx._int(sh_e[1]) and sh_e[1] > 0 and sh_e[1] % 32 == 0
                                and cname_e in valid_codes):
                            R_e, d_e = int(sh_e[0]), int(sh_e[1])
                            if hx.pieces(d_e)[1]:
                                cc_e, _, kS_e, V_e, _ = hx.entry_code_params(rec_e, snapshot=eff_snap, version=hdr_ver)
                                rw_e = hx.row_words(d_e, V_e, kS_e)
                                if nbytes == 4 * R_e * rw_e:
                                    arr_u4 = np.frombuffer(buf, dtype="<u4").reshape(R_e, rw_e)
                                    cbad = fbad = 0
                                    step = max(1, (16 << 20) // rw_e)
                                    for i in range(0, R_e, step):
                                        c, f = hx.check_packedrow_pad_bits(arr_u4[i:i+step], d_e, cc_e, V=V_e, kS=kS_e)
                                        cbad += c
                                        fbad += f
                                    del arr_u4
                                    if cc_e.pm.is_split:
                                        if cbad:
                                            t_errors.append(f"tensor {name!r}: non-zero coarse pad bits in packedrow tail piece")
                                        if fbad:
                                            t_errors.append(f"tensor {name!r}: non-zero fine pad bits in packedrow tail piece")
                                    elif cbad:
                                        t_errors.append(f"tensor {name!r}: non-zero pad bits in packedrow tail piece")
        checked = False
        if got_sha is not None and want_tsha is not None:
            checked = True
            if got_sha != want_tsha:
                t_errors.append(
                    f"tensor {name!r}: payload SHA-256 mismatch "
                    f"(computed {got_sha[:16]} != manifest {str(want_tsha)[:16]})"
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
        gap_errors: list[str] = []
        with open(target_p, "rb") as f_v:
            if target_p in files and identity(target_p, f_v) != files[target_p]:
                raise VerifyError(f"{target_p}: shard replaced before hashing")
            with mmap.mmap(f_v.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                if hasattr(mm, "madvise") and hasattr(mmap, "MADV_SEQUENTIAL"):
                    try:
                        mm.madvise(mmap.MADV_SEQUENTIAL)
                    except OSError:
                        pass
                from fitq.format.hash_scan import hash_ranges

                whole, hashes = "", {}
                if need_whole_sha:
                    parts = {name: [(offset, size) for _, offset, size, _ in spans]
                             for name, _, spans, _ in jobs_io}
                    whole, hashes = hash_ranges(mm, parts, workers=pool_workers)
                with memoryview(mm) as mv:
                    for gs, ge, glbl in gaps_io:
                        if any(mv[gs:ge]):
                            gap_errors.append(f"non-zero padding gap before {glbl} [{gs}, {ge})")

                def inspect(job):
                    return _check_one_tensor(job, mm, hashes.get(job[0]))

                if pool_workers > 1:
                    with ThreadPoolExecutor(max_workers=pool_workers) as pool:
                        out_res = list(pool.map(inspect, jobs_io))
                else:
                    out_res = [inspect(job) for job in jobs_io]
                if target_p in files and identity(target_p, f_v) != files[target_p]:
                    raise VerifyError(f"{target_p}: shard changed during hashing")
                return whole, out_res, gap_errors

    file_sha = _file_sha256(fitq_path)
    results = []
    active_shards = [
        (si, shard_paths[si], shard_sizes_actual[si], shard_data_offsets[si])
        for si in range(len(shards_meta))
        if shard_paths[si].is_file() and shard_sizes_actual[si] > 0
    ]
    want_shard_sha = check_payloads
    if len(active_shards) > 1 and n_workers > 1:
        shard_workers, shard_plan = _plan_shard_verify_schedule(active_shards, n_workers)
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
                        pool_workers=eff_inner,
                    ),
                )
                for si, sp, sz_s, doff_s, eff_inner in shard_plan
            ]
            shard_outcomes = sorted(((si, sfut.result()) for si, sfut in sfuts), key=lambda kv: kv[0])
            for si, (got_ssha, s_res, s_gaps) in shard_outcomes:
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
        errors.append(f"zero or subnormal row scales in {len(zero_scales)} tensor(s): {sample}")

    # 3. Drafter target & hot_vocab metadata checks and model folder completeness (checked BEFORE writing sidecar!)
    is_drafter = bool(meta.get("drafter"))
    if is_drafter:
        dmeta = meta.get("drafter")
        dmeta_obj = dmeta if isinstance(dmeta, dict) else {}
        dtgt = dmeta_obj.get("target")
        if not isinstance(dtgt, dict):
            errors.append("meta.drafter.target: missing or not an object")
        else:
            mtype = dtgt.get("model_type")
            csha = dtgt.get("config_sha256")
            if not isinstance(mtype, str) or not mtype:
                errors.append("meta.drafter.target.model_type: missing or empty")
            if not isinstance(csha, str) or not hx._HEX64_RE.match(csha):
                errors.append("meta.drafter.target.config_sha256: missing or not 64 lowercase hex digits")
            if "weights_sha256" in dtgt:
                wsha = dtgt["weights_sha256"]
                if not isinstance(wsha, str) or not hx._HEX64_RE.match(wsha):
                    errors.append("meta.drafter.target.weights_sha256: not 64 lowercase hex digits")

        hv_present_in_meta = "hot_vocab" in dmeta_obj
        hv_meta = dmeta_obj.get("hot_vocab")
        hv_rec = tensors.get("hot_vocab")
        if hv_rec is not None or hv_present_in_meta:
            hv_k: int | None = None
            if hv_rec is None:
                errors.append("meta.drafter.hot_vocab: metadata is present but tensor 'hot_vocab' is missing")
            else:
                if hv_rec.get("kind") != "exact":
                    errors.append(f"hot_vocab: kind must be 'exact', got {hv_rec.get('kind')!r}")
                if hv_rec.get("dtype") != "U32":
                    errors.append(f"hot_vocab: dtype must be 'U32', got {hv_rec.get('dtype')!r}")
                hv_sh = hv_rec.get("shape")
                if (
                    not isinstance(hv_sh, list)
                    or len(hv_sh) != 1
                    or not isinstance(hv_sh[0], int)
                    or isinstance(hv_sh[0], bool)
                ):
                    errors.append(f"hot_vocab: shape must be 1-D [K], got {hv_sh!r}")
                else:
                    hv_k = int(hv_sh[0])
                    if hv_k <= 0 or (hv_k % 128) != 0:
                        errors.append(f"hot_vocab: count K={hv_k} must be > 0 and divisible by 128")

            hv_want_sha: str | None = None
            if not hv_present_in_meta:
                errors.append("hot_vocab: tensor is present but meta.drafter.hot_vocab is missing")
            elif not isinstance(hv_meta, dict):
                errors.append("meta.drafter.hot_vocab: must be an object")
            else:
                if "tensor" in hv_meta and hv_meta["tensor"] != "hot_vocab":
                    errors.append(f"meta.drafter.hot_vocab.tensor: expected 'hot_vocab', got {hv_meta['tensor']!r}")
                hv_m_count = hv_meta.get("count")
                if not isinstance(hv_m_count, int) or isinstance(hv_m_count, bool) or hv_m_count <= 0:
                    errors.append(f"meta.drafter.hot_vocab.count: expected positive int, got {hv_m_count!r}")
                elif hv_k is not None and hv_m_count != hv_k:
                    errors.append(f"meta.drafter.hot_vocab.count: {hv_m_count} != tensor shape [{hv_k}]")
                if "sha256" in hv_meta:
                    raw_hv_sha = hv_meta["sha256"]
                    if not isinstance(raw_hv_sha, str) or not hx._HEX64_RE.match(raw_hv_sha):
                        errors.append("meta.drafter.hot_vocab.sha256: not 64 lowercase hex digits")
                    else:
                        hv_want_sha = raw_hv_sha

            if (
                hv_rec is not None
                and hv_rec.get("kind") == "exact"
                and hv_rec.get("dtype") == "U32"
                and hv_k is not None
                and hv_k > 0
            ):
                si_hv = hv_rec.get("shard")
                if isinstance(si_hv, int) and 0 <= si_hv < len(shard_paths):
                    st_hdr_hv = shard_st_headers[si_hv]
                    st_name_hv = (hv_rec.get("parts") or {}).get("data")
                    sp_hv = shard_paths[si_hv]
                    if st_hdr_hv is not None and isinstance(st_name_hv, str) and st_name_hv in st_hdr_hv and sp_hv.is_file():
                        s0_hv, s1_hv = int(st_hdr_hv[st_name_hv]["data_offsets"][0]), int(st_hdr_hv[st_name_hv]["data_offsets"][1])
                        want_hv_bytes = hv_k * 4
                        if (s1_hv - s0_hv) != want_hv_bytes:
                            errors.append(f"hot_vocab: payload byte length {s1_hv - s0_hv} != expected {want_hv_bytes}")
                        else:
                            with open(sp_hv, "rb") as hv_fh:
                                hv_fh.seek(int(shard_data_offsets[si_hv]) + s0_hv)
                                hv_raw = hv_fh.read(want_hv_bytes)
                            if len(hv_raw) != want_hv_bytes:
                                errors.append(f"hot_vocab: truncated payload ({len(hv_raw)} B != {want_hv_bytes} B)")
                            else:
                                if hv_want_sha is not None:
                                    got_hv_sha = hashlib.sha256(hv_raw).hexdigest()
                                    if got_hv_sha != hv_want_sha:
                                        errors.append(
                                            f"meta.drafter.hot_vocab.sha256 mismatch "
                                            f"(computed {got_hv_sha[:16]} != metadata {hv_want_sha[:16]})"
                                        )
                                hv_ids = np.frombuffer(hv_raw, dtype="<u4")
                                uniq_cnt = int(np.unique(hv_ids).size)
                                if uniq_cnt != hv_k:
                                    errors.append(
                                        f"hot_vocab: IDs must be unique ({hv_k - uniq_cnt} duplicate(s) in {hv_k} entries)"
                                    )
                                src_obj = dmeta_obj.get("source") if isinstance(dmeta_obj.get("source"), dict) else {}
                                src_cfg = src_obj.get("config") if isinstance(src_obj.get("config"), dict) else {}
                                hv_vocab_sz = src_cfg.get("vocab_size")
                                if hv_vocab_sz is None and isinstance(src_cfg.get("text_config"), dict):
                                    hv_vocab_sz = src_cfg["text_config"].get("vocab_size")
                                if isinstance(hv_vocab_sz, int) and not isinstance(hv_vocab_sz, bool) and hv_vocab_sz > 0:
                                    max_id = int(hv_ids.max())
                                    if max_id >= hv_vocab_sz:
                                        errors.append(
                                            f"hot_vocab: token ID {max_id} >= meta.drafter.source.config.vocab_size {hv_vocab_sz}"
                                        )
        elif dmeta_obj.get("codebooks_sliced_to_hot_vocab"):
            errors.append("meta.drafter.codebooks_sliced_to_hot_vocab is true but hot_vocab is missing")

    folder_checks: dict[str, str] = {}
    is_synthetic_weights_only = (
        require_folder_files is None
        and is_folder
        and not is_drafter
        and "source_files" not in meta
        and isinstance(meta.get("model"), dict)
        and meta["model"].get("model_type") == "fitq_synthetic_v2"
    )
    eff_require_folder_files = (
        False if is_synthetic_weights_only else (is_folder if require_folder_files is None else bool(require_folder_files))
    )
    if is_synthetic_weights_only:
        folder_checks["mode"] = "weights-only (synthetic vector)"

    # 2b. Lightweight pure-NumPy sample decode via reader2 across distinct codes
    sample_decode_checked = 0
    if shards_meta and all(p.is_file() for p in shard_paths):
        sample_decode_checked, sd_errors = _sample_decode_via_reader2(
            tensors, shard_paths, shard_st_headers, shard_data_offsets,
        )
        errors.extend(sd_errors)

    cfg_file = folder / "config.json"
    if not is_drafter and cfg_file.is_file():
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
    if eff_require_folder_files and not is_drafter:
        if not cfg_file.is_file():
            errors.append(f"{folder}: missing config.json")
            folder_checks["config.json"] = "missing"
        else:
            try:
                json.loads(cfg_file.read_text(encoding="utf-8"))
                folder_checks["config.json"] = "ok"
            except Exception:
                folder_checks["config.json"] = "invalid"
        tok_present = [f for f in TOKENIZER_CANDIDATES if (folder / f).is_file()]
        if not tok_present:
            errors.append(f"{folder}: missing tokenizer files (expected at least one of {', '.join(TOKENIZER_CANDIDATES)})")
            folder_checks["tokenizer"] = "missing"
        else:
            folder_checks["tokenizer"] = f"ok ({', '.join(tok_present)})"

    if "source_files" in meta:
        check_folder = folder if eff_require_folder_files else None
        try:
            hx.check_source_files(meta, str(fitq_path), check_folder)
            if check_folder is not None and isinstance(meta.get("source_files"), dict) and meta["source_files"]:
                folder_checks["source_files"] = f"verified ({len(meta['source_files'])} files)"
        except hx.HxFormatError as e:
            errors.append(str(e))
            folder_checks["source_files"] = "mismatch"

    # 4. Whole-manifest SHA-256 sidecar check / write (written only if 0 errors)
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

    vision_b = float(role_bytes.get("vision", 0))
    table_b = float(role_bytes.get("table", 0))
    mtp_b = float(sum(role_bytes.get(r, 0) for r in ("mtp", "mtp_experts", "mtp_fc")))
    text_vram_b = max(0.0, float(sum(role_bytes.values())) - vision_b - table_b - mtp_b)

    final_bpw = mem.resolve_manifest_final_bpw(meta, tensors)
    total_disk_bytes = file_size + sum(shard_sizes_actual)
    receipt = {
        "ok": len(errors) == 0,
        "path": str(fitq_path),
        "folder": str(folder),
        "version": hdr_ver,
        "snapshot": snap,
        "tile_order": str(hdr.get("tile_order")),
        "is_drafter": is_drafter,
        "final_bpw": final_bpw,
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
        "sample_decode_checked": sample_decode_checked,
        "kinds": dict(sorted(kind_counts.items())),
        "codes": dict(sorted(code_counts.items())),
        "native_tp": native_tp,
        "folder_checks": folder_checks,
        "warnings": warnings,
        "errors": errors,
    }
    if errors:
        raise VerifyError("FITQ verification failed:\n  - " + "\n  - ".join(errors))
    if any(identity(path) != saved for path, saved in files.items()):
        raise VerifyError("checkpoint changed during verification")
    if (check_payloads and payloads_checked == len(tensors) and len(files) == len(shards_meta)+1
            and len(active_shards) == len(shards_meta) and not meta.get("partial")):
        scan_receipt(files, meta["signature"], raw_text, publish=True)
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
    lines = [
        "FITQ Verification Receipt — PASS",
        f"  File:              {r['path']}",
        f"  Format:            FITQ {r['snapshot']} (v{r.get('version', 2)}{shard_note})" + (" (drafter)" if r["is_drafter"] else ""),
        *(
            [f"  Average width:     {float(r['final_bpw']):.2f} bpw"]
            if r.get("final_bpw") is not None
            else []
        ),
        f"  On-disk size:      {r['disk_gb']:.3f} GB ({tot_b:,} B)",
        f"  {weights_label:18s} {r['text_gpu_vram_gib']:.3f} GiB",
        f"  SHA-256:           {r['file_sha256']} ({r['sha256_sidecar']})",
        f"  Weights SHA-256:   {r['weights_sha256']}",
        f"  Tensors checked:   {r['tensors_total']:,} ({r['payloads_verified']:,} payload hashes, {r['scales_verified']:,} FP32/FP16 scales finite"
        + (f", {int(r['sample_decode_checked'])} sample-decoded)" if r.get("sample_decode_checked") else ")"),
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
    ap.add_argument(
        "--weights-only",
        action="store_true",
        help="Verify manifest, shards, scales, and sample decodes without requiring config.json / tokenizer files",
    )
    ap.add_argument("--json", action="store_true", dest="as_json", help="Print verification receipt as JSON")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        rec = verify_target(
            a.target,
            write_sha256=a.write_sha256,
            require_folder_files=(False if a.weights_only else None),
        )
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

    run_stage_main(main)
