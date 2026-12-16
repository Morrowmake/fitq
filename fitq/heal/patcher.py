# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Zero-byte (+0 B) binary patcher for native FITQ 2.0 FP32 ``s_row`` row scales.

Supports BOTH single-file (``model.fitq``) AND sharded (``model.fitq`` + ``*.fitq.shard``)
FITQ 2.0-dev (container version 2) checkpoints:
  - Patches ONLY ``FP32 s_row`` bytes of updated ``packed`` tensors.
  - Preserves 100% of packed ``streams`` bytes (verified by SHA-256).
  - Recomputes ``meta.tensor_sha256``, layout-invariant ``meta.weights_sha256``, and ``meta.signature``.
  - Enforces exact ``+0 B`` total disk delta across the entry file and every shard.
  - Runs full ``fitq.verify.verify_target(..., check_payloads=True)`` BEFORE atomic publish.
  - Supports writing to a new destination directory OR safe atomic in-place patching.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import mmap
import os
from pathlib import Path
import shutil
import struct
import time
from typing import Any

import numpy as np
import torch

from fitq.format.container import resolve_weights_path
from fitq.format.header import (
    FORMAT_MAGIC,
    FORMAT_VERSION_20,
    FP32_NORMAL_MIN,
    PREFIX_BYTES,
    _padded_header_len,
    _read_prefix_header_text,
    check_shards_meta,
    header10_text,
)
from fitq.verify import VerifyError, verify_target

FP32_MIN_SAFE: float = max(float(FP32_NORMAL_MIN) * 16.0, 1e-30)
FP32_MAX_SAFE: float = 1e30
_COPY_CHUNK = 32 << 20


class PatchFitq2Error(ValueError):
    """Hard refusal from FITQ 2.0 FP32 ``s_row`` patching or verification."""


def clamp_fp32_scale(s_master: torch.Tensor) -> torch.Tensor:
    """Clamp non-zero FP32 scales away from subnormal / overflow boundaries while preserving sign."""
    s_f32 = s_master.float()
    return torch.where(
        s_f32 >= 0.0,
        s_f32.clamp(min=FP32_MIN_SAFE, max=FP32_MAX_SAFE),
        s_f32.clamp(min=-FP32_MAX_SAFE, max=-FP32_MIN_SAFE),
    )


def export_fp32_scale_bytes(name: str, s_tensor: torch.Tensor) -> bytes:
    """Validate and serialize a 1D FP32 ``s_row`` tensor to little-endian ``<f4`` bytes."""
    if s_tensor.numel() == 0:
        raise PatchFitq2Error(f"{name}.s_row: empty scale tensor")
    s_cpu = s_tensor.detach().cpu().float().contiguous()
    if not bool(torch.isfinite(s_cpu).all().item()):
        raise PatchFitq2Error(f"{name}.s_row: contains NaN or Inf")
    s_safe = clamp_fp32_scale(s_cpu)
    if not bool(torch.isfinite(s_safe).all().item()) or bool((s_safe == 0.0).any().item()):
        raise PatchFitq2Error(f"{name}.s_row: contains non-finite or zero scale after clamp")
    arr = s_safe.numpy().astype("<f4", copy=False)
    if bool((np.abs(arr) < FP32_NORMAL_MIN).any()):
        raise PatchFitq2Error(f"{name}.s_row: contains subnormal FP32 value (< {FP32_NORMAL_MIN})")
    return arr.tobytes()


def _copy_file_stream(src: Path, dst: Path) -> None:
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        while True:
            buf = fi.read(_COPY_CHUNK)
            if not buf:
                break
            fo.write(buf)
        fo.flush()


def _hash_tensors_for_file(
    file_path: Path,
    base_off: int,
    jobs: list[tuple[str, dict[str, Any], bytes | None]],
    *,
    workers: int = 8,
) -> tuple[dict[str, str], dict[str, str]]:
    """Compute updated ``tensor_sha256`` (for patched tensors) and original ``streams`` SHA-256 (for all packed tensors)."""
    if not jobs:
        return {}, {}
    updated_tsha: dict[str, str] = {}
    streams_sha: dict[str, str] = {}
    f_size = file_path.stat().st_size
    if f_size == 0:
        return updated_tsha, streams_sha

    with open(file_path, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            def _do_one(job: tuple[str, dict[str, Any], bytes | None]) -> tuple[str, str | None, str | None]:
                tname, ent, new_srow = job
                parts = ent["parts"]
                t_hex: str | None = None
                s_hex: str | None = None
                with memoryview(mm) as mv:
                    if new_srow is not None:
                        ht = hashlib.sha256()
                        for pname in sorted(parts):
                            if pname == "s_row":
                                ht.update(new_srow)
                            else:
                                p_off, p_nb = int(parts[pname][0]), int(parts[pname][1])
                                start = base_off + p_off
                                with mv[start : start + p_nb] as sl:
                                    ht.update(sl)
                        t_hex = ht.hexdigest()
                    if ent.get("kind") == "packed" and "streams" in parts:
                        p_off, p_nb = int(parts["streams"][0]), int(parts["streams"][1])
                        start = base_off + p_off
                        hs = hashlib.sha256()
                        step = 1 << 24
                        for o in range(0, p_nb, step):
                            with mv[start + o : start + min(p_nb, o + step)] as sl:
                                hs.update(sl)
                        s_hex = hs.hexdigest()
                return tname, t_hex, s_hex

            n_w = max(1, min(int(workers), len(jobs)))
            if n_w > 1:
                with ThreadPoolExecutor(max_workers=n_w, thread_name_prefix="fitq-patch-sha") as pool:
                    results = list(pool.map(_do_one, jobs))
            else:
                results = [_do_one(jb) for jb in jobs]

    for tname, t_hex, s_hex in results:
        if t_hex is not None:
            updated_tsha[tname] = t_hex
        if s_hex is not None:
            streams_sha[tname] = s_hex
    return updated_tsha, streams_sha


def _verify_streams_unchanged(
    file_path: Path,
    base_off: int,
    expected: dict[str, tuple[int, int, str]],
    *,
    workers: int = 8,
) -> None:
    if not expected:
        return
    items = sorted(expected.items())
    with open(file_path, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            def _chk(item: tuple[str, tuple[int, int, str]]) -> str | None:
                tname, (p_off, p_nb, want_sha) = item
                start = base_off + p_off
                hs = hashlib.sha256()
                with memoryview(mm) as mv:
                    step = 1 << 24
                    for o in range(0, p_nb, step):
                        with mv[start + o : start + min(p_nb, o + step)] as sl:
                            hs.update(sl)
                got = hs.hexdigest()
                if got != want_sha:
                    return f"packed streams mutated for {tname!r}: {got[:16]} != {want_sha[:16]}"
                return None

            n_w = max(1, min(int(workers), len(items)))
            if n_w > 1:
                with ThreadPoolExecutor(max_workers=n_w, thread_name_prefix="fitq-patch-chk") as pool:
                    errs = [e for e in pool.map(_chk, items) if e is not None]
            else:
                errs = [e for e in (_chk(it) for it in items) if e is not None]
    if errs:
        raise PatchFitq2Error("; ".join(errs[:5]))


def patch_fitq2_srow(
    src_dir: Path | str,
    dst_dir: Path | str | None,
    healed_scales_fp32: dict[str, torch.Tensor],
    *,
    in_place: bool = False,
    write_sha256: bool = True,
    workers: int | None = None,
    corrupt_byte_offset: int | None = None,
) -> dict[str, Any]:
    """Patch ONLY ``FP32 s_row`` bytes in a FITQ 2.0-dev checkpoint (single-file OR sharded) with exact ``+0 B`` delta.

    Args:
        src_dir: Source FITQ 2.0-dev model folder (or standalone ``.fitq`` file).
        dst_dir: Destination folder (required when ``in_place=False``).
        healed_scales_fp32: Mapping ``{tensor_name: 1D float32 s_row}`` for ``packed`` tensors.
        in_place: If True, stage patched files into ``.partial`` siblings, verify 100%, then atomically replace.
        write_sha256: Update ``<model.fitq>.sha256`` sidecar after verified completion.
        workers: Parallel SHA-256 worker threads (default: ``min(8, cpu_count)``).
        corrupt_byte_offset: TEST HOOK — flip 1 byte at payload offset N (MUST fail verification with ``PatchFitq2Error``).
    """
    t0 = time.time()
    src_p = Path(src_dir)
    if in_place:
        if dst_dir is not None and Path(dst_dir).resolve() != src_p.resolve():
            raise PatchFitq2Error("in_place=True cannot be combined with a distinct dst_dir")
        target_p = src_p
    else:
        if dst_dir is None:
            raise PatchFitq2Error("dst_dir is required when in_place=False")
        target_p = Path(dst_dir)
        if target_p.resolve() == src_p.resolve():
            raise PatchFitq2Error("dst_dir equals src_dir; pass in_place=True for safe atomic in-place patching")

    is_folder = src_p.is_dir()
    src_fitq = resolve_weights_path(src_p)
    if not src_fitq.is_file():
        raise PatchFitq2Error(f"{src_fitq}: FITQ file not found")

    src_entry_size = src_fitq.stat().st_size
    with open(src_fitq, "rb") as f:
        src_H, hdr, _hdr_raw = _read_prefix_header_text(f, src_entry_size, str(src_fitq))

    ver = int(hdr.get("version", 1))
    if ver != FORMAT_VERSION_20:
        raise PatchFitq2Error(
            f"{src_fitq}: FITQ 2.0 FP32 s_row patching requires container version {FORMAT_VERSION_20}, got v{ver}"
        )

    meta = hdr["meta"]
    tensors = hdr["tensors"]
    rf = list(meta.get("required_features") or ())
    shards_meta = check_shards_meta(meta, tensors, str(src_fitq), required_features=rf, version=ver)
    is_sharded = bool(shards_meta)
    src_base = PREFIX_BYTES + src_H
    n_workers = max(1, min(8, os.cpu_count() or 4)) if workers is None else max(1, int(workers))

    # Validate every supplied scale tensor before touching disk
    replaced_bytes: dict[str, bytes] = {}
    patches_by_shard: dict[int, list[tuple[str, int, bytes]]] = {}
    for tname, s_f32 in sorted(healed_scales_fp32.items()):
        ent = tensors.get(tname)
        if ent is None:
            raise PatchFitq2Error(f"unknown tensor for FP32 s_row patch: {tname!r}")
        if ent.get("kind") != "packed":
            raise PatchFitq2Error(f"{tname!r}: only 'packed' tensors can be s_row-patched (got {ent.get('kind')!r})")
        raw = export_fp32_scale_bytes(tname, s_f32)
        s_part = ent.get("parts", {}).get("s_row")
        if not s_part or len(s_part) != 2:
            raise PatchFitq2Error(f"{tname!r}: missing s_row part metadata")
        off, nbytes = int(s_part[0]), int(s_part[1])
        expected_nb = 4 * int(ent["shape"][0])
        if len(raw) != nbytes or nbytes != expected_nb:
            raise PatchFitq2Error(
                f"{tname!r}.s_row byte mismatch: got {len(raw)} B, container has {nbytes} B (expected FP32 {expected_nb} B)"
            )
        s_idx = int(ent["shard"]) if is_sharded else -1
        replaced_bytes[tname] = raw
        patches_by_shard.setdefault(s_idx, []).append((tname, off, raw))

    # Build updated meta with fresh tensor_sha256, weights_sha256, signature
    new_meta = {k: v for k, v in meta.items() if k not in ("signature", "weights_sha256", "sizes", "stats")}
    new_tsha = dict(meta["tensor_sha256"])

    # Compute updated tensor_sha256 and baseline packed streams SHA-256 grouped by physical file
    src_streams_by_shard: dict[int, dict[str, tuple[int, int, str]]] = {}
    if is_sharded:
        for si, sm in enumerate(shards_meta):
            sp = src_fitq.parent / sm["file"]
            if not sp.is_file():
                raise PatchFitq2Error(f"missing source shard file {sp}")
            jobs = [
                (tn, ent, replaced_bytes.get(tn))
                for tn, ent in sorted(tensors.items())
                if int(ent["shard"]) == si and (tn in replaced_bytes or ent.get("kind") == "packed")
            ]
            upd_t, s_sha = _hash_tensors_for_file(sp, 0, jobs, workers=n_workers)
            new_tsha.update(upd_t)
            src_streams_by_shard[si] = {
                tn: (int(tensors[tn]["parts"]["streams"][0]), int(tensors[tn]["parts"]["streams"][1]), digest)
                for tn, digest in s_sha.items()
            }
    else:
        jobs = [
            (tn, ent, replaced_bytes.get(tn))
            for tn, ent in sorted(tensors.items())
            if tn in replaced_bytes or ent.get("kind") == "packed"
        ]
        upd_t, s_sha = _hash_tensors_for_file(src_fitq, src_base, jobs, workers=n_workers)
        new_tsha.update(upd_t)
        src_streams_by_shard[-1] = {
            tn: (int(tensors[tn]["parts"]["streams"][0]), int(tensors[tn]["parts"]["streams"][1]), digest)
            for tn, digest in s_sha.items()
        }

    new_meta["tensor_sha256"] = new_tsha
    new_hdr_text = header10_text(new_meta, tensors, version=FORMAT_VERSION_20)
    new_H = _padded_header_len(len(new_hdr_text))
    if new_H != src_H:
        # Canonical hex SHA-256 digests are fixed 64-byte strings, so header length MUST remain identical (+0 B!)
        raise PatchFitq2Error(f"header length changed during s_row patch ({src_H} -> {new_H} B); expected +0 B")
    new_hdr_padded = new_hdr_text + b" " * (new_H - len(new_hdr_text))
    dst_base = PREFIX_BYTES + new_H

    # Prepare destination staging area
    if in_place:
        stage_dir = target_p / f".fitq_heal_patch_{os.getpid()}.partial" if is_folder else target_p.parent / f".{target_p.name}.patch_{os.getpid()}.partial"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)
        out_fitq = stage_dir / src_fitq.name
    else:
        if is_folder:
            if target_p.exists():
                shutil.rmtree(target_p)
            target_p.mkdir(parents=True, exist_ok=True)
            for child in sorted(src_p.iterdir()):
                if (
                    child.name.endswith(".fitq")
                    or child.name.endswith(".fitq.sha256")
                    or child.name.endswith(".fitq.shard")
                    or child.name.endswith(".partial")
                ):
                    continue
                if child.is_file():
                    shutil.copy2(child, target_p / child.name)
            out_fitq = target_p / src_fitq.name
        else:
            target_p.parent.mkdir(parents=True, exist_ok=True)
            out_fitq = target_p
        stage_dir = out_fitq.parent

    created_temps: list[Path] = []
    try:
        src_total_bytes = src_entry_size
        dst_total_bytes = 0
        staged_shards: list[tuple[Path, Path, int]] = []  # (tmp_path, final_path, shard_idx)

        if is_sharded:
            # Entry file holds ONLY prefix + header (16 + H bytes)
            tmp_entry = out_fitq.with_name(out_fitq.name + ".partial")
            created_temps.append(tmp_entry)
            with open(tmp_entry, "wb") as fo:
                fo.write(FORMAT_MAGIC + struct.pack("<IQ", FORMAT_VERSION_20, new_H))
                fo.write(new_hdr_padded)
                fo.flush()
                os.fsync(fo.fileno())
            dst_total_bytes += tmp_entry.stat().st_size

            # Copy & patch each shard into stage_dir (for in-place, unchanged shards can be hardlinked/symlinked for verify)
            for si, sm in enumerate(shards_meta):
                src_sp = src_fitq.parent / sm["file"]
                src_sz = src_sp.stat().st_size
                src_total_bytes += src_sz
                dst_sp = stage_dir / sm["file"]
                shard_patches = patches_by_shard.get(si, [])
                need_write_shard = bool(shard_patches) or (not in_place) or (corrupt_byte_offset is not None and si == 0)
                if need_write_shard:
                    _copy_file_stream(src_sp, dst_sp)
                    if in_place:
                        created_temps.append(dst_sp)
                    if shard_patches or (corrupt_byte_offset is not None and si == 0):
                        with open(dst_sp, "r+b") as fp:
                            for _tn, off, raw in shard_patches:
                                fp.seek(off)
                                fp.write(raw)
                            if corrupt_byte_offset is not None and si == 0:
                                fp.seek(int(corrupt_byte_offset))
                                b0 = fp.read(1)
                                if not b0:
                                    raise PatchFitq2Error(f"corrupt_byte_offset {corrupt_byte_offset} out of range")
                                fp.seek(int(corrupt_byte_offset))
                                fp.write(bytes([b0[0] ^ 0xFF]))
                            fp.flush()
                            os.fsync(fp.fileno())
                    got_sz = dst_sp.stat().st_size
                    if got_sz != src_sz:
                        raise PatchFitq2Error(f"shard {sm['file']!r} size changed ({src_sz} -> {got_sz} B)")
                    dst_total_bytes += got_sz
                    staged_shards.append((dst_sp, (src_fitq.parent if in_place else target_p) / sm["file"], si))
                else:
                    # Unmodified shard during in-place patch: link into stage_dir for verify_target
                    os.link(src_sp, dst_sp)
                    created_temps.append(dst_sp)
                    dst_total_bytes += src_sz

            # Verify staged sharded checkpoint (every tensor SHA-256, header sig, weights_sha256, finite FP32 scales)
            prev_v = os.environ.get("HXFILE_VERIFIED")
            os.environ["HXFILE_VERIFIED"] = ""
            try:
                receipt = verify_target(
                    tmp_entry, write_sha256=False, check_payloads=True, require_folder_files=False, workers=n_workers
                )
            except VerifyError as e:
                raise PatchFitq2Error(f"post-patch fitq verify failed: {e}") from e
            finally:
                if prev_v is None:
                    os.environ.pop("HXFILE_VERIFIED", None)
                else:
                    os.environ["HXFILE_VERIFIED"] = prev_v

            # Verify 100% of packed streams bytes are bit-identical across every shard
            for si, sm in enumerate(shards_meta):
                _verify_streams_unchanged(
                    stage_dir / sm["file"], 0, src_streams_by_shard.get(si, {}), workers=n_workers
                )

            disk_delta_bytes = int(dst_total_bytes - src_total_bytes)
            if disk_delta_bytes != 0:
                raise PatchFitq2Error(f"expected +0 B disk delta, got {disk_delta_bytes:+d} B")

            # Atomic publish
            if in_place:
                for tmp_sp, final_sp, _si in staged_shards:
                    os.replace(tmp_sp, final_sp)
                os.replace(tmp_entry, src_fitq)
                shutil.rmtree(stage_dir, ignore_errors=True)
                final_fitq = src_fitq
                final_root = src_p
            else:
                os.replace(tmp_entry, out_fitq)
                final_fitq = out_fitq
                final_root = target_p
        else:
            # Single-file FITQ 2.0-dev
            tmp_fitq = out_fitq.with_name(out_fitq.name + ".partial")
            created_temps.append(tmp_fitq)
            with open(src_fitq, "rb") as fin, open(tmp_fitq, "wb") as fout:
                fout.write(FORMAT_MAGIC + struct.pack("<IQ", FORMAT_VERSION_20, new_H))
                fout.write(new_hdr_padded)
                fin.seek(src_base)
                while True:
                    buf = fin.read(_COPY_CHUNK)
                    if not buf:
                        break
                    fout.write(buf)
                fout.flush()

            with open(tmp_fitq, "r+b") as fpatch:
                for _tn, off, raw in patches_by_shard.get(-1, []):
                    fpatch.seek(dst_base + off)
                    fpatch.write(raw)
                if corrupt_byte_offset is not None:
                    abs_c = dst_base + int(corrupt_byte_offset)
                    fpatch.seek(abs_c)
                    b0 = fpatch.read(1)
                    if not b0:
                        raise PatchFitq2Error(f"corrupt_byte_offset {corrupt_byte_offset} out of range")
                    fpatch.seek(abs_c)
                    fpatch.write(bytes([b0[0] ^ 0xFF]))
                fpatch.flush()
                os.fsync(fpatch.fileno())

            dst_total_bytes = tmp_fitq.stat().st_size
            disk_delta_bytes = int(dst_total_bytes - src_total_bytes)
            if disk_delta_bytes != 0:
                raise PatchFitq2Error(
                    f"expected +0 B disk delta, got {disk_delta_bytes:+d} B (src={src_total_bytes}, dst={dst_total_bytes})"
                )

            prev_v = os.environ.get("HXFILE_VERIFIED")
            os.environ["HXFILE_VERIFIED"] = ""
            try:
                receipt = verify_target(
                    tmp_fitq, write_sha256=False, check_payloads=True, require_folder_files=False, workers=n_workers
                )
            except VerifyError as e:
                raise PatchFitq2Error(f"post-patch fitq verify failed: {e}") from e
            finally:
                if prev_v is None:
                    os.environ.pop("HXFILE_VERIFIED", None)
                else:
                    os.environ["HXFILE_VERIFIED"] = prev_v

            _verify_streams_unchanged(tmp_fitq, dst_base, src_streams_by_shard.get(-1, {}), workers=n_workers)

            if in_place:
                os.replace(tmp_fitq, src_fitq)
                shutil.rmtree(stage_dir, ignore_errors=True)
                final_fitq = src_fitq
                final_root = src_p
            else:
                os.replace(tmp_fitq, out_fitq)
                final_fitq = out_fitq
                final_root = target_p

        # Final folder verification & sha256 sidecar update
        if in_place:
            stale_sidecar = final_fitq.with_name(final_fitq.name + ".sha256")
            if stale_sidecar.is_file():
                stale_sidecar.unlink()
        if is_folder:
            verify_target(
                final_root, write_sha256=write_sha256, check_payloads=False, require_folder_files=True, workers=n_workers
            )
        elif write_sha256:
            verify_target(
                final_fitq, write_sha256=True, check_payloads=False, require_folder_files=False, workers=n_workers
            )

        n_streams_ok = sum(len(d) for d in src_streams_by_shard.values())
        return {
            "ok": True,
            "container_version": FORMAT_VERSION_20,
            "sharded": is_sharded,
            "n_shards": len(shards_meta) if is_sharded else 0,
            "src_bytes": src_total_bytes,
            "dst_bytes": dst_total_bytes,
            "disk_delta_bytes": disk_delta_bytes,
            "patched_packed_scales": len(replaced_bytes),
            "packed_streams_verified_identical": n_streams_ok,
            "verify_errors": 0,
            "weights_sha256": receipt.get("weights_sha256"),
            "out_path": str(final_root),
            "elapsed_s": round(time.time() - t0, 2),
        }
    except BaseException:
        for tp in created_temps:
            try:
                if tp.exists():
                    tp.unlink()
            except OSError:
                pass
        if in_place and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise
