# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Zero-byte (+0 B) binary patcher for native FITQ 2.0 FP32 ``s_row`` row scales on safetensors shards.

Supports BOTH single-shard (``model.safetensors``) AND multi-shard (``model-0000k-of-0000n.safetensors``)
FITQ 2.0-dev checkpoints (``fitq_manifest.json`` + ``model.safetensors.index.json`` + ``*.safetensors``):
  - Patches ONLY ``FP32 s_row`` bytes of updated ``packed`` tensors directly in-place inside safetensors shards.
  - Preserves 100% of safetensors headers, 256 B / 16 KiB alignment, and packed ``streams`` bytes (verified by SHA-256).
  - Recomputes shard ``sha256``, ``meta.tensor_sha256``, layout-invariant ``meta.weights_sha256``, and ``meta.signature``.
  - Enforces exact ``+0 B`` total disk delta across ``fitq_manifest.json`` and every safetensors shard.
  - Runs full ``fitq.verify.verify_target(..., check_payloads=True)`` BEFORE atomic publish.
  - Supports writing to a new destination directory OR safe atomic in-place patching.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import mmap
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

import numpy as np
import torch

from fitq.format.container import resolve_weights_path
from fitq.format.header import (
    FORMAT_VERSION_20,
    FP32_NORMAL_MIN,
    MANIFEST_NAME,
    SAFETENSORS_EXT,
    check_shards_meta,
    header10_text,
    header_weights_sha256,
    index_name_for_shards,
    is_v2_manifest_path,
    read_manifest_text,
    read_safetensors_header,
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


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_tensors_for_shard(
    file_path: Path,
    jobs: list[tuple[str, dict[str, tuple[int, int]], bool, bytes | None]],
    *,
    workers: int = 8,
) -> tuple[dict[str, str], dict[str, str]]:
    """Compute updated ``tensor_sha256`` (for patched tensors) and baseline ``streams`` SHA-256 (for all packed)."""
    if not jobs:
        return {}, {}
    updated_tsha: dict[str, str] = {}
    streams_sha: dict[str, str] = {}
    f_size = file_path.stat().st_size
    if f_size == 0:
        return updated_tsha, streams_sha

    with open(file_path, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            def _do_one(
                job: tuple[str, dict[str, tuple[int, int]], bool, bytes | None],
            ) -> tuple[str, str | None, str | None]:
                tname, part_locs, is_packed, new_srow = job
                t_hex: str | None = None
                s_hex: str | None = None
                with memoryview(mm) as mv:
                    if new_srow is not None:
                        ht = hashlib.sha256()
                        for pname in sorted(part_locs):
                            if pname == "s_row":
                                ht.update(new_srow)
                            else:
                                start, nb = part_locs[pname]
                                with mv[start : start + nb] as sl:
                                    ht.update(sl)
                        t_hex = ht.hexdigest()
                    if is_packed and "streams" in part_locs:
                        start, nb = part_locs["streams"]
                        hs = hashlib.sha256()
                        step = 1 << 24
                        for o in range(0, nb, step):
                            with mv[start + o : start + min(nb, o + step)] as sl:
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
                tname, (start, nb, want_sha) = item
                hs = hashlib.sha256()
                with memoryview(mm) as mv:
                    step = 1 << 24
                    for o in range(0, nb, step):
                        with mv[start + o : start + min(nb, o + step)] as sl:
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
    expected_weights_sha256: str | None = None,
) -> dict[str, Any]:
    """Patch ONLY ``FP32 s_row`` bytes in a FITQ 2.0-dev safetensors checkpoint with exact ``+0 B`` delta.

    Args:
        src_dir: Source FITQ 2.0-dev model folder (or ``fitq_manifest.json``).
        dst_dir: Destination folder (required when ``in_place=False``).
        healed_scales_fp32: Mapping ``{tensor_name: 1D float32 s_row}`` for ``packed`` tensors.
        in_place: If True, stage patched files into a ``.partial`` sibling dir, verify 100%, then atomically replace.
        write_sha256: Update ``fitq_manifest.json.sha256`` sidecar after verified completion.
        workers: Parallel SHA-256 worker threads (default: ``min(8, cpu_count)``).
        corrupt_byte_offset: TEST HOOK — flip 1 byte at shard 0 data offset N (MUST fail with ``PatchFitq2Error``).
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

    src_manifest = resolve_weights_path(src_p)
    if not src_manifest.is_file():
        raise PatchFitq2Error(f"{src_manifest}: FITQ manifest not found")
    if not is_v2_manifest_path(src_manifest):
        raise PatchFitq2Error(
            f"{src_manifest}: FITQ 2.0 FP32 s_row patching requires FITQ 2.0 safetensors manifest ({MANIFEST_NAME})"
        )
    src_folder = src_manifest.parent
    is_folder = src_p.is_dir()

    src_manifest_size = src_manifest.stat().st_size
    try:
        src_H, hdr, _hdr_raw = read_manifest_text(src_manifest)
    except Exception as e:
        raise PatchFitq2Error(f"{src_manifest}: unreadable FITQ 2.0 manifest: {e}") from None

    ver = int(hdr.get("version", 1))
    if ver != FORMAT_VERSION_20:
        raise PatchFitq2Error(
            f"{src_manifest}: FITQ 2.0 FP32 s_row patching requires container version {FORMAT_VERSION_20}, got v{ver}"
        )

    meta = hdr["meta"]
    tensors = hdr["tensors"]
    rf = list(meta.get("required_features") or ())
    shards_meta = check_shards_meta(meta, tensors, str(src_manifest), required_features=rf, version=ver)
    n_shards = len(shards_meta)
    is_multi_shard = n_shards > 1
    idx_name = index_name_for_shards(shards_meta)
    n_workers = max(1, min(8, os.cpu_count() or 4)) if workers is None else max(1, int(workers))

    # Read safetensors headers of all shards to resolve exact absolute file byte offsets of every part
    shard_st_headers: list[dict[str, Any]] = []
    shard_data_offsets: list[int] = []
    for sm in shards_meta:
        sp = src_folder / sm["file"]
        if not sp.is_file():
            raise PatchFitq2Error(f"missing source safetensors shard {sp}")
        with open(sp, "rb") as sf:
            doff, st_hdr, _ = read_safetensors_header(sf, sp.stat().st_size, str(sp))
        shard_st_headers.append(st_hdr)
        shard_data_offsets.append(doff)

    part_locs_by_tensor: dict[str, dict[str, tuple[int, int]]] = {}
    for tn, ent in tensors.items():
        si = int(ent["shard"])
        st_hdr = shard_st_headers[si]
        doff = shard_data_offsets[si]
        locs: dict[str, tuple[int, int]] = {}
        for pn, st_name in ent["parts"].items():
            st_ent = st_hdr.get(st_name)
            if not isinstance(st_ent, dict):
                raise PatchFitq2Error(f"{tn}.{pn}: safetensors tensor {st_name!r} missing from shard {shards_meta[si]['file']!r}")
            s0, s1 = int(st_ent["data_offsets"][0]), int(st_ent["data_offsets"][1])
            locs[pn] = (doff + s0, s1 - s0)
        part_locs_by_tensor[tn] = locs

    # Validate every supplied FP32 scale tensor before touching disk
    replaced_bytes: dict[str, bytes] = {}
    patches_by_shard: dict[int, list[tuple[str, int, bytes]]] = {}
    for tname, s_f32 in sorted(healed_scales_fp32.items()):
        ent = tensors.get(tname)
        if ent is None:
            raise PatchFitq2Error(f"unknown tensor for FP32 s_row patch: {tname!r}")
        if ent.get("kind") != "packed":
            raise PatchFitq2Error(f"{tname!r}: only 'packed' tensors can be s_row-patched (got {ent.get('kind')!r})")
        raw = export_fp32_scale_bytes(tname, s_f32)
        s_loc = part_locs_by_tensor[tname].get("s_row")
        if s_loc is None:
            raise PatchFitq2Error(f"{tname!r}: missing s_row part metadata")
        abs_off, nbytes = s_loc
        expected_nb = 4 * int(ent["shape"][0])
        if len(raw) != nbytes or nbytes != expected_nb:
            raise PatchFitq2Error(
                f"{tname!r}.s_row byte mismatch: got {len(raw)} B, shard has {nbytes} B (expected FP32 {expected_nb} B)"
            )
        si = int(ent["shard"])
        replaced_bytes[tname] = raw
        patches_by_shard.setdefault(si, []).append((tname, abs_off, raw))

    # Compute updated tensor_sha256 and baseline packed streams SHA-256 per shard
    new_tsha = dict(meta["tensor_sha256"])
    src_streams_by_shard: dict[int, dict[str, tuple[int, int, str]]] = {}
    for si, sm in enumerate(shards_meta):
        sp = src_folder / sm["file"]
        jobs = [
            (tn, part_locs_by_tensor[tn], ent.get("kind") == "packed", replaced_bytes.get(tn))
            for tn, ent in sorted(tensors.items())
            if int(ent["shard"]) == si and (tn in replaced_bytes or ent.get("kind") == "packed")
        ]
        upd_t, s_sha = _hash_tensors_for_shard(sp, jobs, workers=n_workers)
        new_tsha.update(upd_t)
        src_streams_by_shard[si] = {
            tn: (part_locs_by_tensor[tn]["streams"][0], part_locs_by_tensor[tn]["streams"][1], digest)
            for tn, digest in s_sha.items()
        }

    # Prepare destination staging area (NEVER destroy target_p before full verification!)
    backup_dir: Path | None = None
    if in_place:
        stage_dir = src_folder / f".fitq_heal_patch_{os.getpid()}.partial"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)
        out_root = src_folder
    else:
        target_res = target_p.resolve()
        target_res.parent.mkdir(parents=True, exist_ok=True)
        stage_dir = target_res.parent / f".{target_res.name}.fitq_heal_stage_{os.getpid()}.partial"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)
        for child in sorted(src_folder.iterdir()):
            if (
                child.name == MANIFEST_NAME
                or child.name == MANIFEST_NAME + ".sha256"
                or child.name.endswith(SAFETENSORS_EXT)
                or child.name.endswith(".partial")
            ):
                continue
            if child.is_file():
                shutil.copy2(child, stage_dir / child.name)
        out_root = target_p

    # In in_place mode, link (or copy on non-hardlink filesystems) index.json into stage_dir so verify_target validates completely
    src_idx = src_folder / idx_name
    if in_place and src_idx.is_file():
        try:
            os.link(src_idx, stage_dir / idx_name)
        except OSError:
            _copy_file_stream(src_idx, stage_dir / idx_name)

    keep_backup_for_recovery = False
    try:
        src_total_bytes = src_manifest_size
        dst_total_bytes = 0
        staged_shards: list[tuple[Path, Path, int]] = []
        new_shards_meta = [dict(sm) for sm in shards_meta]

        for si, sm in enumerate(shards_meta):
            src_sp = src_folder / sm["file"]
            src_sz = src_sp.stat().st_size
            src_total_bytes += src_sz
            dst_sp = stage_dir / sm["file"]
            shard_patches = patches_by_shard.get(si, [])
            need_write_shard = bool(shard_patches) or (not in_place) or (corrupt_byte_offset is not None and si == 0)
            if need_write_shard:
                _copy_file_stream(src_sp, dst_sp)
                if shard_patches or (corrupt_byte_offset is not None and si == 0):
                    with open(dst_sp, "r+b") as fp:
                        for _tn, abs_off, raw in shard_patches:
                            fp.seek(abs_off)
                            fp.write(raw)
                        if corrupt_byte_offset is not None and si == 0:
                            c_pos = shard_data_offsets[0] + int(corrupt_byte_offset)
                            fp.seek(c_pos)
                            b0 = fp.read(1)
                            if not b0:
                                raise PatchFitq2Error(f"corrupt_byte_offset {corrupt_byte_offset} out of range")
                            fp.seek(c_pos)
                            fp.write(bytes([b0[0] ^ 0xFF]))
                        fp.flush()
                        os.fsync(fp.fileno())
                got_sz = dst_sp.stat().st_size
                if got_sz != src_sz:
                    raise PatchFitq2Error(f"shard {sm['file']!r} size changed ({src_sz} -> {got_sz} B)")
                # Recompute whole-shard SHA-256 only for modified shards (NOT when corrupt hook is planted,
                # so verify catches the planted byte flip against the expected shard/tensor hash!)
                if shard_patches and corrupt_byte_offset is None:
                    new_shards_meta[si]["sha256"] = _file_sha256(dst_sp)
                dst_total_bytes += got_sz
                staged_shards.append((dst_sp, out_root / sm["file"], si))
            else:
                try:
                    os.link(src_sp, dst_sp)
                except OSError:
                    _copy_file_stream(src_sp, dst_sp)
                dst_total_bytes += src_sz

        # Build updated fitq_manifest.json with fresh shard sha256s, tensor_sha256, weights_sha256, signature
        new_meta = {k: v for k, v in meta.items() if k not in ("signature", "weights_sha256", "sizes", "stats")}
        new_meta["shards"] = new_shards_meta
        new_meta["tensor_sha256"] = new_tsha
        new_man_bytes = header10_text(new_meta, tensors, version=FORMAT_VERSION_20)
        if len(new_man_bytes) != src_H:
            raise PatchFitq2Error(
                f"manifest length changed during s_row patch ({src_H} -> {len(new_man_bytes)} B); expected +0 B"
            )

        staged_manifest = stage_dir / MANIFEST_NAME
        tmp_manifest = stage_dir / (MANIFEST_NAME + ".partial")
        with open(tmp_manifest, "wb") as fo:
            fo.write(new_man_bytes)
            fo.flush()
            os.fsync(fo.fileno())
        os.replace(tmp_manifest, staged_manifest)
        dst_total_bytes += staged_manifest.stat().st_size

        # Full end-to-end verification BEFORE atomic publish!
        prev_v = os.environ.get("HXFILE_VERIFIED")
        os.environ["HXFILE_VERIFIED"] = ""
        try:
            receipt = verify_target(
                staged_manifest, write_sha256=False, check_payloads=True, require_folder_files=False, workers=n_workers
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
            _verify_streams_unchanged(stage_dir / sm["file"], src_streams_by_shard.get(si, {}), workers=n_workers)

        disk_delta_bytes = int(dst_total_bytes - src_total_bytes)
        if disk_delta_bytes != 0:
            raise PatchFitq2Error(f"expected +0 B disk delta, got {disk_delta_bytes:+d} B")

        if expected_weights_sha256:
            got_wsha = str(receipt.get("weights_sha256") or "")
            if got_wsha != str(expected_weights_sha256):
                raise PatchFitq2Error(
                    f"rollback weights_sha256 mismatch: restored {got_wsha[:16]} != original {str(expected_weights_sha256)[:16]}"
                )

        # Atomic publish ONLY after full verification passes
        if in_place:
            backup_dir = src_folder / f".fitq_heal_backup_{os.getpid()}.partial"
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            backup_dir.mkdir(parents=True, exist_ok=True)
            originals_to_backup = [final_sp for _tmp_sp, final_sp, _si in staged_shards] + [src_manifest]
            stale_sidecar = src_manifest.with_name(src_manifest.name + ".sha256")
            if stale_sidecar.is_file():
                originals_to_backup.append(stale_sidecar)
            for orig_fp in originals_to_backup:
                bak_fp = backup_dir / orig_fp.name
                try:
                    os.link(orig_fp, bak_fp)
                except OSError:
                    _copy_file_stream(orig_fp, bak_fp)

            swapped: list[Path] = []
            try:
                for tmp_sp, final_sp, _si in staged_shards:
                    os.replace(tmp_sp, final_sp)
                    swapped.append(final_sp)
                os.replace(staged_manifest, src_manifest)
                swapped.append(src_manifest)
            except BaseException:
                rollback_ok = True
                for swapped_p in swapped:
                    bak_p = backup_dir / swapped_p.name
                    if bak_p.exists():
                        try:
                            os.replace(bak_p, swapped_p)
                        except OSError:
                            rollback_ok = False
                if not rollback_ok:
                    keep_backup_for_recovery = True
                raise

            if stale_sidecar.is_file():
                stale_sidecar.unlink()
            final_manifest = src_manifest
            final_root = src_p
            if is_folder:
                verify_target(
                    final_root, write_sha256=write_sha256, check_payloads=False, require_folder_files=True, workers=n_workers
                )
            elif write_sha256:
                verify_target(
                    final_manifest, write_sha256=True, check_payloads=False, require_folder_files=False, workers=n_workers
                )
            shutil.rmtree(stage_dir, ignore_errors=True)
            shutil.rmtree(backup_dir, ignore_errors=True)
            backup_dir = None
        else:
            # Verify folder completeness and write .sha256 inside stage_dir BEFORE swapping into target_p
            if is_folder:
                verify_target(
                    stage_dir, write_sha256=write_sha256, check_payloads=False, require_folder_files=True, workers=n_workers
                )
            elif write_sha256:
                verify_target(
                    staged_manifest, write_sha256=True, check_payloads=False, require_folder_files=False, workers=n_workers
                )
            if target_res.exists():
                old_dir = target_res.parent / f".{target_res.name}.fitq_heal_old_{os.getpid()}.partial"
                if old_dir.exists():
                    shutil.rmtree(old_dir)
                os.rename(target_res, old_dir)
                try:
                    os.rename(stage_dir, target_res)
                except BaseException:
                    try:
                        os.rename(old_dir, target_res)
                    except OSError:
                        pass
                    raise
                shutil.rmtree(old_dir, ignore_errors=True)
            else:
                os.rename(stage_dir, target_res)
            final_root = target_p

        n_streams_ok = sum(len(d) for d in src_streams_by_shard.values())
        return {
            "ok": True,
            "container_version": FORMAT_VERSION_20,
            "sharded": is_multi_shard,
            "n_shards": n_shards,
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
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        if backup_dir is not None and backup_dir.exists() and not keep_backup_for_recovery:
            shutil.rmtree(backup_dir, ignore_errors=True)
        raise


def save_srow_rollback_sidecar(
    ckpt_dir: Path | str,
    sidecar_path: Path | str,
) -> dict[str, Any]:
    """Snapshot all original ``FP32 s_row`` tensors + ``weights_sha256`` into a reversible safetensors sidecar."""
    from safetensors.torch import save_file

    src_p = Path(ckpt_dir)
    src_manifest = resolve_weights_path(src_p)
    if not src_manifest.is_file() or not is_v2_manifest_path(src_manifest):
        raise PatchFitq2Error(f"{src_manifest}: FITQ 2.0 manifest not found for rollback sidecar")
    src_folder = src_manifest.parent
    _h, hdr, raw = read_manifest_text(src_manifest)
    meta = hdr["meta"]
    tensors_meta = hdr.get("tensors") or {}
    shards_meta = meta.get("shards") or [{"file": meta.get("weights_file", f"model{SAFETENSORS_EXT}")}]
    base_wsha = meta.get("weights_sha256")
    if not isinstance(meta.get("tensor_sha256"), dict) or base_wsha != header_weights_sha256(hdr, raw):
        raise PatchFitq2Error(f"{src_manifest}: missing or inconsistent weights_sha256 for rollback")

    shard_st_headers: list[dict[str, Any]] = []
    shard_data_offsets: list[int] = []
    for sm in shards_meta:
        sp = src_folder / sm["file"]
        with open(sp, "rb") as sf:
            doff, st_hdr, _ = read_safetensors_header(sf, sp.stat().st_size, str(sp))
        shard_st_headers.append(st_hdr)
        shard_data_offsets.append(doff)

    # Snapshot ONLY 'packed' tensors' FP32 s_row bytes (matching patch_fitq2_srow's exact scope)
    srows: dict[str, torch.Tensor] = {}
    by_shard: dict[int, list[tuple[str, int, int]]] = {}
    for tname, ent in tensors_meta.items():
        if ent.get("kind") != "packed":
            continue
        si = int(ent["shard"])
        st_name = (ent.get("parts") or {}).get("s_row")
        if not st_name:
            continue
        st_ent = shard_st_headers[si].get(st_name)
        if not isinstance(st_ent, dict):
            continue
        s0, s1 = int(st_ent["data_offsets"][0]), int(st_ent["data_offsets"][1])
        doff = shard_data_offsets[si]
        by_shard.setdefault(si, []).append((tname, doff + s0, s1 - s0))

    for si, items in by_shard.items():
        sp = src_folder / shards_meta[si]["file"]
        with open(sp, "rb") as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                for tname, abs_off, nbytes in items:
                    raw_b = bytes(mm[abs_off : abs_off + nbytes])
                    arr = np.frombuffer(raw_b, dtype="<f4").copy()
                    srows[tname] = torch.from_numpy(arr)

    if not srows:
        raise PatchFitq2Error(f"{src_p}: no packed FP32 s_row tensors found to snapshot")

    out_p = Path(sidecar_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(out_p.name + ".tmp")
    save_file(
        srows,
        str(tmp_p),
        metadata={
            "format": "fitq2-srow-rollback/1",
            "base_weights_sha256": base_wsha,
            "tensor_count": str(len(srows)),
        },
    )
    os.replace(tmp_p, out_p)
    return {
        "ok": True,
        "sidecar_path": str(out_p),
        "tensor_count": len(srows),
        "base_weights_sha256": base_wsha,
        "sidecar_bytes": int(out_p.stat().st_size),
    }


def revert_srow_rollback_sidecar(
    ckpt_dir: Path | str,
    sidecar_path: Path | str,
    *,
    write_sha256: bool = True,
    workers: int | None = None,
) -> dict[str, Any]:
    """Restore original ``FP32 s_row`` tensors from a rollback sidecar and verify exact ``weights_sha256``."""
    from safetensors import safe_open

    sc_p = Path(sidecar_path)
    if not sc_p.is_file():
        raise PatchFitq2Error(f"{sc_p}: rollback sidecar not found")

    srows: dict[str, torch.Tensor] = {}
    with safe_open(str(sc_p), framework="pt", device="cpu") as sf:
        md = sf.metadata() or {}
        if md.get("format") != "fitq2-srow-rollback/1":
            raise PatchFitq2Error(f"{sc_p}: unexpected rollback sidecar format {md.get('format')!r}")
        want_wsha = md.get("base_weights_sha256", "")
        if not re.fullmatch(r"[0-9a-f]{64}", want_wsha):
            raise PatchFitq2Error(f"{sc_p}: rollback base_weights_sha256 must be 64 lowercase hex digits")
        for k in sf.keys():
            srows[k] = sf.get_tensor(k).float().contiguous()

    if not srows:
        raise PatchFitq2Error(f"{sc_p}: rollback sidecar contains 0 tensors")

    receipt = patch_fitq2_srow(
        ckpt_dir,
        None,
        srows,
        in_place=True,
        write_sha256=write_sha256,
        workers=workers,
        expected_weights_sha256=want_wsha,
    )
    got_wsha = str(receipt.get("weights_sha256") or "")
    receipt["reverted_from"] = str(sc_p)
    receipt["restored_exact_sha256"] = got_wsha == want_wsha
    return receipt

