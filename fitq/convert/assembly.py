# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Final FITQ container assembly: table encoding, ends quantization, sidecars, DirectWriter/WritePool, and verification."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import torch

from fitq.convert import dead_neurons, expert_fired
from fitq.convert.cli_args import effective_starts, exact_stored, fp32_ieee, vision_records
from fitq.convert.runtime.version import deploy_record, version as converter_version
from fitq.convert.sources import pathfree
from fitq.format import block_float
from fitq.format.codes import CodeChoice
from fitq.format.container import (
    MANIFEST_NAME,
    STATS_NAME,
    WEIGHTS_NAME,
    DirectWriter,
    Names,
    WritePool,
    check_source_files,
    copy_source_files,
    read as fitq_read,
    render_config_with_quantization_config,
    source_files_meta,
    write_stats_sidecar,
)
from fitq.format.records import ExactTensor

DELETE_AS_WRITTEN_FREE_RATIO = 1.25
PREFLIGHT_LOW_DISK_RATIO = 2.1
SHM_STREAMS_HEADROOM_BYTES = 8 << 30       # 8 GiB free headroom on /dev/shm
SHM_STREAMS_RAM_HEADROOM_BYTES = 16 << 30  # 16 GiB host RAM headroom above 2-parity streams
SHM_STREAMS_PREFIX = "fitq-streams-"


def _block_float_streams(ck, key, role, *, stream: bool = True) -> list:
    """The shipped bytes of a block-scaled weight and of its scale (``stream``: read while writing, else in memory); []
    for a weight stored as values (BF16 / FP32)."""
    src = ck.blockfp(key) if hasattr(ck, "blockfp") else None
    if src is None:
        return []
    done = ck.__dict__.setdefault("_block_float", {})   # shipped() reads the tensor; both passes ask
    if key not in done:
        done[key] = block_float.shipped(src)
    return block_float.records(src, role, done[key], stream=stream)


def _as_shipped(ck, records, *, stream: bool = True):
    """``records``, not packed yet, with every exact tensor of a block-scaled weight replaced by its shipped bytes and
    scale."""
    for r in records:
        yield from (isinstance(r, ExactTensor) and _block_float_streams(ck, r.name, r.role, stream=stream)) or (r,)


def _exact_stream(ck, key, role, budget=64 << 20):
    """Stream plain safetensors and supported row-local decoders in both assembly passes."""
    from fitq.convert.ckpt import Checkpoint
    from fitq.format.writer import DiskPartRef, ExactStream

    if not isinstance(ck, Checkpoint):
        return None
    src = ck.blockfp(key)
    if src is None:
        h = ck.info(key)
        a, b = h["data_offsets"]
        if b - a < budget:
            return None
        ref = DiskPartRef(str(ck.path / ck.map[key]), b - a, h["base"] + a)
        return ExactStream(key, role, tuple(h["shape"]), ref, ck.dtype(key))
    if len(src.shape) != 2 or math.prod(src.shape) * 4 < budget:
        return None
    if src.kind not in ("mxfp4", "mxfp8", "nvfp4", "fp8_f32", "fp8_e8m0_2d"):
        return None
    n, width = src.shape
    align = 1
    if src.kind in ("fp8_f32", "fp8_e8m0_2d"):
        scale = src.raw[src.scale_name or (key + "_scale_inv")]["shape"]
        if len(scale) == 2 and scale[0] != n and math.prod(scale) > 1:
            if src.block_size:
                align = int(src.block_size[0])
            elif scale[0] > 0 and n % scale[0] == 0:
                align = n // scale[0]
            else:
                return None
    step = max(1, budget // (32 * width * align)) * align

    def decoded():
        for start in range(0, n, step):
            yield torch.from_numpy(src.values(rows=slice(start, min(n, start + step))))

    return ExactStream(key, role, tuple(src.shape), decoded)


class InsufficientDiskError(RuntimeError):
    """Raised before writing output checkpoint when free disk space is below the safety threshold without --low-disk-noresume."""


def resolve_auto_stream_roots(
    *,
    stream_dirs: str | None,
    tdir: Path,
    work: Path,
    sig: str,
    est_stream_bytes: int,
    keep_work: bool = False,
    is_worker: bool = False,
    resumed: bool = False,
    log=print,
    shm_root: Path | None = None,
    shm_free_override: int | None = None,
    shm_reserved_bytes: int = 0,
    avail_ram_override: int | None = None,
) -> tuple[dict[int, Path], Path | None]:
    """Resolve 2-parity stream directories, auto-routing to ``/dev/shm/fitq-streams-<hash>`` when safe headroom fits.

    - Explicit ``--stream-dirs`` always wins.
    - Existing ``<tdir>/streams/placement.json`` (resume or joining ``--worker``) or existing ``*.h[01].bin`` files on
      disk are preserved verbatim so crash-resume never switches drives mid-run.
    - ``--keep-work``, ``FITQ_SHM_STREAMS=0|off|false``, small/missing ``/dev/shm``, or insufficient host RAM
      seamlessly fall back to ``<tdir>/streams``.
    """
    from fitq.convert.runner import available_host_ram_bytes
    from fitq.convert.runtime.workers import PLACEMENT, stream_roots

    if stream_dirs is not None:
        return stream_roots(stream_dirs, tdir), None
    rec = Path(tdir) / "streams" / PLACEMENT
    if rec.is_file():
        have = json.loads(rec.read_text())
        r0, r1 = Path(have["h0"]), Path(have["h1"])
        auto_dir = r0 if (r0 == r1 and r0.name.startswith(SHM_STREAMS_PREFIX)) else None
        if auto_dir is not None and not auto_dir.is_dir() and not resumed:
            rec.unlink(missing_ok=True)
        else:
            if auto_dir is not None and auto_dir.is_dir():
                from fitq.convert.runtime.ux import register_shm_owner
                register_shm_owner(auto_dir, kind="streams")
            return {0: r0, 1: r1}, auto_dir
    disk_dir = Path(tdir) / "streams"
    if disk_dir.is_dir() and any(disk_dir.glob("*.h[01].bin")):
        return stream_roots(None, tdir), None
    if is_worker or keep_work or resumed or int(est_stream_bytes) <= 0:
        return stream_roots(None, tdir), None
    env_flag = os.environ.get("FITQ_SHM_STREAMS", "auto").strip().lower()
    if env_flag in ("0", "off", "false", "no"):
        return stream_roots(None, tdir), None
    shm_base = Path("/dev/shm") if shm_root is None else Path(shm_root)
    if not (shm_base.is_dir() and os.access(shm_base, os.W_OK | os.X_OK)):
        return stream_roots(None, tdir), None
    try:
        shm_free = int(shm_free_override) if shm_free_override is not None else int(shutil.disk_usage(shm_base).free)
    except OSError:
        return stream_roots(None, tdir), None
    shm_free = max(0, shm_free - max(0, int(shm_reserved_bytes)))
    two_par = int(2 * int(est_stream_bytes))
    if shm_free < two_par + SHM_STREAMS_HEADROOM_BYTES:
        return stream_roots(None, tdir), None
    avail_ram = int(avail_ram_override) if avail_ram_override is not None else available_host_ram_bytes()
    if avail_ram is not None and (avail_ram < two_par + SHM_STREAMS_RAM_HEADROOM_BYTES or two_par > (avail_ram // 4)):
        return stream_roots(None, tdir), None
    from fitq.convert.runtime.ux import make_fitq_shm_dir, write_shm_owner_meta

    tag = hashlib.sha256(f"{Path(work).resolve()}:{sig}".encode()).hexdigest()[:16]
    shm_dir = make_fitq_shm_dir("streams", tag, shm_root=shm_base)
    write_shm_owner_meta(shm_dir, kind="streams")
    log(
        f"streams: auto-routing 2-parity hidden states ({two_par / (1 << 30):.2f} GiB) to {shm_dir} "
        f"(/dev/shm free {shm_free / (1 << 30):.1f} GiB)"
    )
    return {0: shm_dir, 1: shm_dir}, shm_dir


def persist_active_shm_streams_to_disk(
    shm_dir: Path | None,
    streams: dict | None,
    tdir: Path,
    *,
    state_path: Path,
    exit_phases: set[str] | frozenset[str] | tuple[str, ...],
) -> bool:
    """Before unlinking ``/dev/shm/fitq-streams-*`` on interrupt/exit, copy the committed active parity stream(s)
    back to ``<tdir>/streams/`` and atomically update ``placement.json`` so crash-resume stays 100% intact.

    When the run has not committed layer 0 yet (``next == 0``) or has already finished trunk/ends
    (``phase in exit_phases``), removes any stale ``placement.json`` pointing to the unlinked shm dir instead.
    """
    if shm_dir is None:
        return False
    from fitq.convert.runtime.workers import PLACEMENT

    disk_dir = Path(tdir) / "streams"
    rec_p = disk_dir / PLACEMENT
    disk_next, disk_par, disk_phase = 0, 0, None
    try:
        if state_path.is_file():
            doc = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                disk_next = int(doc.get("next", 0))
                disk_par = int(doc.get("parity", 0))
                disk_phase = doc.get("phase")
    except (OSError, ValueError, TypeError):
        disk_next = 0

    need_persist = bool(disk_next > 0 and disk_phase not in exit_phases and streams)
    if not need_persist:
        try:
            if rec_p.is_file():
                have = json.loads(rec_p.read_text(encoding="utf-8"))
                if Path(have.get("h0", "")) == Path(shm_dir) or Path(have.get("h1", "")) == Path(shm_dir):
                    rec_p.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass
        return False

    try:
        disk_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    try:
        disk_dev = disk_dir.stat().st_dev
    except OSError:
        disk_dev = None
    candidates: list[tuple[object, Path]] = []
    for st_obj in list(streams.values()):
        created_map = getattr(st_obj, "created", None)
        if isinstance(created_map, dict) and created_map.get(disk_par):
            # Never persist freshly-created empty sparse files (e.g., after a failed resume check).
            continue
        try:
            src = st_obj.path(disk_par)
            if not (src.is_file() and src.stat().st_size == st_obj.nbytes):
                continue
        except OSError:
            continue
        candidates.append((st_obj, src))
    if not candidates:
        return False

    copied_dsts: list[Path] = []
    persisted = 0
    for st_obj, src in candidates:
        dst = disk_dir / src.name
        tmp: Path | None = None
        try:
            same_fs = disk_dev is not None and src.stat().st_dev == disk_dev
            if same_fs:
                # Zero-copy atomic move on the same filesystem (e.g. --work on /dev/shm):
                # uses 0 extra bytes so crash-persist still succeeds even at 100% quota/disk.
                try:
                    os.replace(src, dst)
                    persisted += 1
                    continue
                except OSError:
                    pass
            tmp = disk_dir / f".{src.name}.{os.getpid()}.tmp"
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
            tmp = None
            copied_dsts.append(dst)
            persisted += 1
        except OSError:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
            continue
    if persisted == len(candidates):
        from fitq.convert.runtime.atomic import atomic_write_json

        resolved = str(disk_dir.resolve())
        try:
            atomic_write_json(rec_p, {"h0": resolved, "h1": resolved})
            return True
        except OSError:
            return False
    # Partial cross-FS persistence failed: remove partial copies so placement.json is not corrupted.
    for dst in copied_dsts:
        try:
            dst.unlink(missing_ok=True)
        except OSError:
            pass
    return False


def teardown_auto_shm_streams(
    shm_dir: Path | None,
    streams: dict | None,
    tdir: Path,
    *,
    state_path: Path,
    exit_phases: set[str] | frozenset[str] | tuple[str, ...],
    persist: bool = True,
) -> None:
    """Persist committed active parity streams (best-effort) and ALWAYS unlink ``/dev/shm/fitq-streams-*``."""
    try:
        if persist:
            persist_active_shm_streams_to_disk(
                shm_dir, streams, tdir, state_path=state_path, exit_phases=exit_phases,
            )
    finally:
        cleanup_auto_shm_streams(shm_dir, streams, keep=False)


def cleanup_auto_shm_streams(shm_dir: Path | None, streams: dict | None = None, *, keep: bool = False) -> None:
    """Close stream mmaps and remove an auto-routed ``/dev/shm/fitq-streams-*`` directory (used by atexit)."""
    if keep or shm_dir is None:
        return
    if streams:
        for st_obj in list(streams.values()):
            if hasattr(st_obj, "h") and isinstance(st_obj.h, dict):
                st_obj.h.clear()
        streams.clear()
        gc.collect()
    p = Path(shm_dir)
    if p.name.startswith(SHM_STREAMS_PREFIX) and p.is_dir():
        shutil.rmtree(p, ignore_errors=True)


def estimate_planned_fitq_bytes(arch, st, choice, *, prot=None) -> int:
    """Fast header-only estimate of planned output checkpoint size in bytes (reuses ``prot.file_bytes`` when present)."""
    if prot is not None and getattr(prot, "file_bytes", 0):
        return int(prot.file_bytes)
    bpw = float(getattr(choice, "bits_per_weight", 4.0))
    total = 0
    for k in arch.ck.map:
        info = arch.ck.info(k)
        n = 1
        for s in (info.get("shape") or ()):
            n *= int(s)
        _role, kind = st.classify(k)
        if kind == "exact" and info.get("blockfp") and block_float.describe(src := arch.ck.blockfp(k)):
            total += sum(h["data_offsets"][1] - h["data_offsets"][0] for h in src.raw.values())
        elif kind == "exact":
            dt = str(info.get("dtype", "BF16"))
            eb = 4 if dt in ("F32", "I32") else (8 if dt in ("F64", "I64") else (1 if dt in ("U8", "I8", "BOOL") else 2))
            total += n * eb
        else:
            total += int(n * (bpw / 8.0) * 1.04)
    return int(total)


def preflight_disk_advisory(
    *,
    work: Path,
    folder: Path,
    planned_bytes: int,
    low_disk: bool,
    keep_work: bool = False,
    partial: bool = False,
    record_to: str | None = None,
    scratch_bytes: int = 0,
    free_bytes_override: int | None = None,
    same_fs_override: bool | None = None,
    existing_layers_override: int | None = None,
) -> str | None:
    """Upfront disk headroom check before Layer 0: returns a loud WARNING advising ``--low-disk-noresume`` when tight, else None."""
    if low_disk or partial or record_to or int(planned_bytes) <= 0:
        return None
    out_probe = Path(folder)
    while not out_probe.exists() and out_probe != out_probe.parent:
        out_probe = out_probe.parent
    work_probe = Path(work)
    while not work_probe.exists() and work_probe != work_probe.parent:
        work_probe = work_probe.parent
    if same_fs_override is not None:
        same_fs = bool(same_fs_override)
    else:
        try:
            same_fs = (os.stat(work_probe).st_dev == os.stat(out_probe).st_dev)
        except OSError:
            same_fs = True
    if free_bytes_override is not None:
        free_bytes = int(free_bytes_override)
    else:
        try:
            free_bytes = int(shutil.disk_usage(out_probe).free)
        except OSError:
            return None
    existing_layers = (
        int(existing_layers_override)
        if existing_layers_override is not None
        else _dir_bytes(Path(work) / "layers")
    )
    planned = int(planned_bytes)
    scratch = max(0, int(scratch_bytes))
    if same_fs:
        need = max(
            int(PREFLIGHT_LOW_DISK_RATIO * planned),
            int(DELETE_AS_WRITTEN_FREE_RATIO * planned) + scratch,
        )
        if free_bytes + existing_layers >= need:
            return None
        action = (
            "Move --work to another drive or free disk space before continuing."
            if keep_work
            else "Pass --low-disk-noresume now, move --work to another drive, or free disk space before continuing."
        )
        return (
            f"WARNING: tight free disk space on target filesystem before Layer 0: "
            f"{free_bytes / 1e9:.2f} GB free vs ~{planned / 1e9:.2f} GB planned {WEIGHTS_NAME} "
            f"(~{need / 1e9:.2f} GB recommended without --low-disk-noresume"
            + (f", incl. ~{scratch / 1e9:.2f} GB scratch" if scratch > 0 else "")
            + ").\n"
            f"WARNING: Final assembly requires >= {DELETE_AS_WRITTEN_FREE_RATIO:.2f}x planned size free "
            f"alongside work/layers/*.pt and will refuse after conversion unless space is freed or --low-disk-noresume is set.\n"
            f"WARNING: {action}"
        )
    need_out = int(DELETE_AS_WRITTEN_FREE_RATIO * planned)
    if free_bytes >= need_out:
        return None
    return (
        f"WARNING: tight free disk space on output filesystem before Layer 0: "
        f"{free_bytes / 1e9:.2f} GB free vs ~{planned / 1e9:.2f} GB planned {WEIGHTS_NAME} "
        f"(~{need_out / 1e9:.2f} GB needed with {DELETE_AS_WRITTEN_FREE_RATIO:.2f}x margin). "
        f"Free space on {out_probe} before continuing."
    )


def prune_internal_hout_file(
    *,
    filename: str,
    layer_key: str,
    layer_file: Path,
    state: dict,
    work: Path,
    folder: Path,
    model_dir: Path,
    hout_dir: Path | None,
    hout_internal: bool,
    hout_legacy: bool = False,
    keep_work: bool = False,
    partial: bool = False,
    record_to: str | None = None,
    is_worker: bool = False,
    last_of_layer: bool = True,
) -> int:
    """Safely delete a single internal ``work/hout/<filename>`` file after its layer is atomically committed and saved.

    Deletes ONLY when EVERY guard holds:
      - ``hout_internal`` is True, not legacy, and ``hout_dir`` resolves strictly inside ``work`` (never overlapping
        ``folder`` or ``model_dir``),
      - ``not keep_work``, ``not partial``, ``not record_to``, ``not is_worker``, and ``last_of_layer`` is True,
      - ``layer_file`` exists on disk, ``state['layers'][layer_key] == 'assembled'``, and ``filename`` is already
        recorded in ``state['hout']['files_read']`` (caller MUST call ``save_state()`` BEFORE invoking this).

    Returns reclaimed bytes (0 if skipped or already deleted). Never deletes anything from an external ``--hout`` dir.
    """
    from fitq.convert.runtime.workers import LayerStatus

    if (not hout_internal or hout_legacy or hout_dir is None
            or keep_work or partial or record_to or is_worker or not last_of_layer):
        return 0
    if not layer_file.is_file():
        return 0
    if (state.get("layers") or {}).get(layer_key) != LayerStatus.ASSEMBLED.value:
        return 0
    hout_st = state.get("hout")
    if not isinstance(hout_st, dict) or filename not in (hout_st.get("files_read") or {}):
        return 0

    protected = [folder, model_dir]
    hpath = Path(hout_dir)
    try:
        wres = work.resolve()
        hres = hpath.resolve()
        if hres == wres or not hres.is_relative_to(wres):
            return 0
    except OSError:
        return 0
    if _path_overlaps(hpath, protected):
        return 0

    target = hpath / filename
    if not target.is_file():
        return 0
    try:
        tres = target.resolve()
        if tres == hres or not tres.is_relative_to(hres):
            return 0
    except OSError:
        return 0
    if _path_overlaps(target, protected):
        return 0

    try:
        nbytes = int(target.stat().st_size)
        target.unlink(missing_ok=True)
        return nbytes
    except OSError:
        return 0


def _dir_bytes(path: Path) -> int:
    """Return total logical byte size of a file or directory tree (0 if missing)."""
    if not path.exists():
        return 0
    if path.is_file() or path.is_symlink():
        try:
            return int(path.stat().st_size)
        except OSError:
            return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += int((Path(root) / fn).stat().st_size)
            except OSError:
                pass
    return total


def _path_overlaps(target: Path, protected: list[Path]) -> bool:
    """Return True if deleting ``target`` could delete or contain any path in ``protected`` (or filesystem root)."""
    try:
        tres = target.resolve()
        if tres == tres.parent:
            return True
        for p in protected:
            pres = p.resolve()
            if tres == pres or pres.is_relative_to(tres):
                return True
    except OSError:
        return True
    return False


def _reclaim_pre_assembly_scratch(
    *,
    work: Path,
    tdir: Path,
    capd: Path,
    folder: Path,
    model_dir: Path,
    streams: dict,
    hsrc=None,
    hout_dir: Path | None = None,
    hout_internal: bool = False,
    round_from: str | None = None,
    record_to: str | None = None,
    keep_work: bool = False,
    partial: bool = False,
    log=print,
) -> int:
    """Reclaim finished scratch (streams, capture, internal hout) strictly BEFORE final checkpoint assembly.

    Never deletes anything when ``keep_work`` or ``partial`` is True, never deletes a ``--round-from`` /
    ``--record-to`` recording, never deletes a user-supplied external ``--hout`` directory, and never touches
    any path that overlaps the output folder or source model directory. Returns reclaimed bytes.
    """
    if keep_work or partial:
        return 0

    protected = [folder, model_dir]
    reclaimed = 0
    removed_labels: list[str] = []

    # 1. Close stream mmaps so Linux reclaims disk blocks immediately on unlink, then remove stream files/dir.
    extra_stream_files: list[Path] = []
    if streams:
        for st_obj in list(streams.values()):
            if hasattr(st_obj, "path") and callable(st_obj.path):
                for p_idx in (0, 1):
                    try:
                        extra_stream_files.append(Path(st_obj.path(p_idx)))
                    except Exception:
                        pass
            if hasattr(st_obj, "h") and isinstance(st_obj.h, dict):
                st_obj.h.clear()
        streams.clear()
        gc.collect()

    sdir = tdir / "streams"
    auto_shm_dirs: set[Path] = set()
    placement_p = sdir / "placement.json"
    if placement_p.is_file():
        try:
            have_p = json.loads(placement_p.read_text())
            for pv in have_p.values():
                pp = Path(pv)
                if pp.name.startswith(SHM_STREAMS_PREFIX):
                    auto_shm_dirs.add(pp)
        except (OSError, ValueError, TypeError):
            pass
    stream_reclaimed = 0
    if sdir.is_dir() and not _path_overlaps(sdir, protected):
        stream_reclaimed += _dir_bytes(sdir)
        shutil.rmtree(sdir, ignore_errors=True)
    for sf in extra_stream_files:
        if sf.parent.name.startswith(SHM_STREAMS_PREFIX):
            auto_shm_dirs.add(sf.parent)
        if sf.is_file() and not _path_overlaps(sf, protected):
            stream_reclaimed += _dir_bytes(sf)
            try:
                sf.unlink(missing_ok=True)
            except OSError:
                pass
    for adir in auto_shm_dirs:
        if adir.is_dir() and not _path_overlaps(adir, protected):
            stream_reclaimed += _dir_bytes(adir)
            shutil.rmtree(adir, ignore_errors=True)
    if stream_reclaimed > 0:
        reclaimed += stream_reclaimed
        removed_labels.append("streams")

    from fitq.convert.runtime.sidecar import SIDECAR_DIRNAME
    lc_dir = tdir / SIDECAR_DIRNAME
    if lc_dir.is_dir() and not _path_overlaps(lc_dir, protected):
        lc_b = _dir_bytes(lc_dir)
        shutil.rmtree(lc_dir, ignore_errors=True)
        reclaimed += lc_b
        if lc_b > 0:
            removed_labels.append(SIDECAR_DIRNAME)

    # 2. Remove transient capture & capshard directories (NEVER delete a --round-from / --record-to recording).
    if not round_from and not record_to:
        tcap = tdir / "capture"
        try:
            same_cap = capd.resolve() == tcap.resolve()
        except OSError:
            same_cap = False
        if same_cap and tcap.is_dir() and not _path_overlaps(tcap, protected):
            cap_b = _dir_bytes(tcap)
            shutil.rmtree(tcap, ignore_errors=True)
            reclaimed += cap_b
            if cap_b > 0:
                removed_labels.append("capture")
    tcs = tdir / "capshard"
    if tcs.is_dir() and not _path_overlaps(tcs, protected):
        from fitq.convert.runtime import capshard as _capshard
        cs_b = _dir_bytes(tcs)
        for sub_d in list(tcs.iterdir()):
            if sub_d.is_dir():
                _capshard.cleanup_accum(sub_d)
        shutil.rmtree(tcs, ignore_errors=True)
        reclaimed += cs_b
        if cs_b > 0:
            removed_labels.append("capshard")

    # 3. Close HoutSource and remove internal hout directory ONLY when built internally for this run.
    if hsrc is not None and hasattr(hsrc, "close") and callable(hsrc.close):
        hsrc.close()
    if hout_internal and hout_dir is not None:
        hpath = Path(hout_dir)
        try:
            wres = work.resolve()
            hres = hpath.resolve()
            in_work = hres != wres and hres.is_relative_to(wres)
        except OSError:
            in_work = False
        if in_work and hpath.is_dir() and not _path_overlaps(hpath, protected):
            hb = _dir_bytes(hpath)
            shutil.rmtree(hpath, ignore_errors=True)
            reclaimed += hb
            if hb > 0:
                removed_labels.append("hout")
        for aux_root, aux_name in ((work, "hout_in"), (tdir, "hout_work")):
            aux = aux_root / aux_name
            try:
                aux_ok = aux.is_dir() and aux.resolve() != aux_root.resolve() and aux.resolve().is_relative_to(aux_root.resolve())
            except OSError:
                aux_ok = False
            if aux_ok and not _path_overlaps(aux, protected):
                reclaimed += _dir_bytes(aux)
                shutil.rmtree(aux, ignore_errors=True)

    if reclaimed > 0:
        detail = f" ({', '.join(removed_labels)})" if removed_labels else ""
        log(f"pre-assembly cleanup: reclaimed {reclaimed / 1e9:.3f} GB of finished scratch{detail}")
    return reclaimed


def _resolve_assembly_disk_policy(
    *,
    layers_dir: Path,
    out_dir: Path,
    planned_bytes: int,
    low_disk: bool,
    keep_work: bool,
    partial: bool,
    save_orig: bool,
    fingerprint: bool,
    free_bytes_override: int | None = None,
    same_fs_override: bool | None = None,
) -> tuple[str, int | None, bool]:
    """Decide final-assembly disk policy: ``('delete' | 'fail' | 'keep', free_bytes, same_fs)``.

    - ``low_disk`` + ``keep_work`` raises ``ValueError`` (mutually exclusive).
    - ``low_disk=True`` enables delete-as-written (``'delete'``) on full runs (not ``partial``/``save_orig``/``fingerprint``).
    - ``low_disk=False`` NEVER silently deletes layer checkpoints; if ``same_fs`` and
      ``free_bytes < int(1.25 * planned_bytes)``, returns ``'fail'`` so assembly refuses loudly before writing while
      leaving every ``work/layers/*.pt`` checkpoint intact for instant resume.
    """
    if low_disk and keep_work:
        raise ValueError(
            "--low-disk-noresume and --keep-work are mutually exclusive: --low-disk-noresume deletes layer checkpoints during final assembly"
        )
    if same_fs_override is not None:
        same_fs = bool(same_fs_override)
    else:
        try:
            same_fs = (
                layers_dir.exists()
                and out_dir.exists()
                and os.stat(layers_dir).st_dev == os.stat(out_dir).st_dev
            )
        except OSError:
            same_fs = False
    if free_bytes_override is not None:
        free_bytes: int | None = int(free_bytes_override)
    else:
        try:
            free_bytes = int(shutil.disk_usage(out_dir).free)
        except OSError:
            free_bytes = None

    if int(planned_bytes) <= 0:
        return "keep", free_bytes, same_fs
    if low_disk:
        if partial or save_orig or fingerprint:
            return "keep", free_bytes, same_fs
        return "delete", free_bytes, same_fs
    threshold = int(DELETE_AS_WRITTEN_FREE_RATIO * int(planned_bytes))
    if same_fs and free_bytes is not None and free_bytes < threshold:
        return "fail", free_bytes, same_fs
    return "keep", free_bytes, same_fs


def _format_low_disk_error(free_bytes: int, planned_bytes: int, layers_dir: Path) -> str:
    free_gb = free_bytes / 1e9
    plan_gb = planned_bytes / 1e9
    need_gb = (DELETE_AS_WRITTEN_FREE_RATIO * planned_bytes) / 1e9
    return (
        f"INSUFFICIENT FREE DISK SPACE before final assembly: {free_gb:.2f} GB free vs "
        f"{plan_gb:.2f} GB planned {WEIGHTS_NAME} ({need_gb:.2f} GB needed with "
        f"{DELETE_AS_WRITTEN_FREE_RATIO:.2f}x safety margin).\n"
        f"All quantized layer checkpoints in {layers_dir} were kept intact for instant resume.\n"
        f"To finish writing {WEIGHTS_NAME}, choose one of:\n"
        f"  1. Free disk space on the target filesystem and re-run the same command;\n"
        f"  2. Move --work to another drive and re-run; or\n"
        f"  3. Re-run the same command with --low-disk-noresume, which deletes each work/layers/*.pt "
        f"checkpoint immediately after copying it into {WEIGHTS_NAME} "
        f"(WARNING: resuming from a crash will not be possible if interrupted during final assembly)."
    )


def _format_low_disk_warning(free_bytes: int | None, planned_bytes: int) -> str:
    plan_gb = planned_bytes / 1e9
    space_info = (
        f" ({free_bytes / 1e9:.2f} GB free vs {plan_gb:.2f} GB planned {WEIGHTS_NAME})"
        if free_bytes is not None
        else f" ({plan_gb:.2f} GB planned {WEIGHTS_NAME})"
    )
    return (
        f"WARNING: --low-disk-noresume mode active{space_info}.\n"
        f"WARNING: Each work/layers/*.pt file will be deleted immediately after its bytes are written into "
        f"{WEIGHTS_NAME} to minimize peak disk usage.\n"
        f"WARNING: Resuming from a crash will NOT be possible if interrupted during final assembly."
    )


def _skip_partial_tensor(
    k: str,
    role: str,
    kind: str,
    *,
    layer_re,
    todo,
    with_ends: bool,
) -> bool:
    """Return True when ``exact_records`` should skip checkpoint tensor ``k`` during a ``partial`` (--layers) write.

    Host lookup tables (``table`` / ``table_const``, e.g. ``layers.1.engram.embed.weight``) are treated as
    outside-layer ends even when their tensor name matches ``layer_re``, so ``--layers 0,1`` without
    ``--with-ends`` never materializes multi-hundred-GiB tables into host RAM, while ``--with-ends`` (or a
    full non-partial conversion) includes them normally.
    """
    mm = layer_re.match(k)
    outside = not mm or role in ("table", "table_const")
    if outside and not with_ends:
        return True
    if not outside and (int(mm.group(1)) not in todo or kind != "exact"):
        return True
    return False


def table_key(k: str, unique_leaf: bool) -> str:
    """Short unique part key for a host-side lookup table tensor."""
    return k.split(".")[-2] if unique_leaf else k.replace(".", "_")


_DEFAULT_TABLE_STRIPE_MIN_BYTES = 512 << 20  # >= 512 MiB packed table -> disk-backed row-sharded stripes
_DEFAULT_TABLE_STRIPE_BYTES = 2 << 30        # ~2 GiB packed rows per stripe (good balance across 1..16 GPUs)


def _table_stripe_thresholds() -> tuple[int, int]:
    """Return ``(min_bytes_to_stripe, target_stripe_bytes)`` with optional env overrides for testing/tuning."""
    raw_min = os.environ.get("FITQ_TABLE_STRIPE_MIN_BYTES")
    raw_sz = os.environ.get("FITQ_TABLE_STRIPE_BYTES")
    min_b = int(raw_min) if (raw_min and raw_min.strip().isdigit()) else _DEFAULT_TABLE_STRIPE_MIN_BYTES
    stripe_b = int(raw_sz) if (raw_sz and raw_sz.strip().isdigit()) else _DEFAULT_TABLE_STRIPE_BYTES
    return max(1, min_b), max(1, stripe_b)


def is_striped_table(arch, k: str, choice) -> bool:
    """True when table ``k`` should use disk-backed multi-GPU row-striped encoding."""
    if choice not in ("int8row",) and not isinstance(choice, CodeChoice):
        return False
    sh = arch.ck.shape(k)
    if len(sh) != 2:
        return False
    from fitq.format.tables import table_packed_row_bytes

    _, row_b = table_packed_row_bytes(int(sh[1]), choice)
    min_b, _ = _table_stripe_thresholds()
    return int(sh[0]) * int(row_b) >= min_b


def _table_stripe_ranges(R: int, row_b: int) -> list[tuple[int, int]]:
    _, stripe_b = _table_stripe_thresholds()
    rows_per_stripe = max(128, (max(1, stripe_b // max(1, row_b)) // 128) * 128)
    return [(r0, min(R, r0 + rows_per_stripe)) for r0 in range(0, R, rows_per_stripe)]


def _make_table_row_reader(arch, k: str, dev: str):
    import numpy as np

    if k in arch.ck.blocks:
        blk_src = arch.ck.blocks[k]
        if (
            torch.device(dev).type == "cuda"
            and getattr(blk_src, "kind", None) in ("mxfp8", "nvfp4", "mxfp4")
        ):
            from fitq.format.blockfp import dequant_torch

            def _prefetch_blk_cuda(r0: int, r1: int, _src=blk_src):
                return _src.raw_bytes(None, slice(r0, r1))

            def _to_chunk_blk_cuda(raw, _src=blk_src, _dev=dev):
                d_np, s_np, ts = raw
                d_t = torch.from_numpy(d_np).to(_dev)
                s_t = torch.from_numpy(s_np).to(_dev)
                return dequant_torch(_src.kind, d_t, s_t, ts=ts, elem=_src.elem, check_finite=True)

            def _read_rows(r0: int, r1: int):
                return _to_chunk_blk_cuda(_prefetch_blk_cuda(r0, r1))

            _read_rows.prefetch_cpu = _prefetch_blk_cuda
            _read_rows.to_chunk = _to_chunk_blk_cuda
            return _read_rows

        def _read_rows_blk(r0: int, r1: int, _src=blk_src):
            return torch.from_numpy(_src.values(None, slice(r0, r1)))

        _read_rows_blk.prefetch_cpu = _read_rows_blk
        _read_rows_blk.to_chunk = lambda x: x
        return _read_rows_blk

    mm = arch.ck.memmap(k)
    dt = arch.ck.dtype(k)

    def _read_rows_mm(r0: int, r1: int, _mm=mm, _dt=dt):
        t = torch.from_numpy(np.array(_mm[r0:r1], copy=True))
        return t.view(torch.bfloat16) if _dt == "BF16" else t

    _read_rows_mm.prefetch_cpu = _read_rows_mm
    _read_rows_mm.to_chunk = lambda x: x
    return _read_rows_mm


def _table_jobs(tables, directory, *, shared, worker_state=None, lock_name: str = ".table-locks"):
    """Claim shards or row stripes. Only the lead waits for other encoders before assembly."""
    if not shared:
        yield from tables
        return
    try:
        import fcntl
    except ImportError:
        if worker_state is None:
            yield from tables
        return
    from fitq.convert.runtime.workers import RunPhase

    # All workers use the same sorted manifest order. Byte-range locks release on
    # process death. Hold each through both the part save and its plan sidecar.
    todo = list(enumerate(tables))
    if lock_name == ".table-stripe-locks":
        # A completed table may have disappeared from another worker's todo list.
        todo = [(int.from_bytes(hashlib.sha256(f"{item[0]}:{item[4]}".encode()).digest()[:7], "little"), item)
                for _, item in todo]
    with (directory / lock_name).open("a+b") as lock:
        for blocking in (False, True):
            busy = []
            for i, name in todo:
                try:
                    fcntl.lockf(lock, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB), 1, i)
                except BlockingIOError:
                    if blocking:
                        raise
                    busy.append((i, name))
                    continue
                try:
                    # During low-disk assembly the writer may already be deleting
                    # parts. A worker waking up late must never recreate them.
                    if worker_state is not None:
                        if json.loads(worker_state.read_bytes())["phase"] != RunPhase.TABLES.value:
                            return
                    yield name
                finally:
                    fcntl.lockf(lock, fcntl.LOCK_UN, 1, i)
            if worker_state is not None or not busy:
                return
            todo = busy


def _ensure_preallocated_table_files(directory: Path, key: str, data_key: str, want_s: int, want_d: int) -> tuple[Path, Path]:
    """Idempotently pre-allocate sparse scale/data backing files for concurrent disjoint-stripe pwrite."""
    s_path = directory / f"{key}.scale.bin"
    d_path = directory / f"{key}.{data_key}.bin"
    lock_p = directory / f".{key}.alloc.lock"
    try:
        import fcntl
    except ImportError:
        fcntl = None
    with lock_p.open("a+b") as lf:
        if fcntl is not None:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            for p, want in ((s_path, want_s), (d_path, want_d)):
                fd = os.open(str(p), os.O_CREAT | os.O_RDWR, 0o644)
                try:
                    if os.fstat(fd).st_size != want:
                        if (directory / f"{key}.stripes" / "plan.json").exists():
                            raise ValueError(f"{key}: partial stripe backing size changed")
                        os.ftruncate(fd, want)
                finally:
                    os.close(fd)
        finally:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return s_path, d_path


def encode_tables(
    arch,
    st,
    tables: list[str],
    a,
    dev: str,
    clock,
    chunk_store_cls,
    log,
    *,
    worker_state=None,
) -> bool:
    """Encode host-side n-gram lookup tables (e.g. PLE / Engram) into TABLE.parts/. Returns unique_leaf."""
    unique_leaf = len({k.split(".")[-2] for k in tables}) == len(tables)
    if a.table != "exact" and tables:
        from fitq.format.tables import (
            encode_table_streamed,
            encode_table_stripe_to_files,
            finalize_disk_table_record,
            int8_rows,
            packed_rows,
            table_packed_row_bytes,
        )
        from fitq.format.writer import PrepackedRecord, pack_record, plan_sidecar_path, write_plan_sidecar
        file_names = Names.of(st.record_names())
        tstore = chunk_store_cls("TABLE")
        multi_gpu = bool(worker_state is not None or getattr(a, "expert_workers", False))
        c = a.table_choice
        from fitq.convert.runtime import direct_tables, low_disk
        direct = [k for k in tables if direct_tables.eligible(a, arch, k, tstore.dir, table_key(k, unique_leaf))]
        tables_all = tables
        tables = [k for k in tables if k not in direct]
        large_tables = [k for k in tables if is_striped_table(arch, k, c)]
        small_tables = [k for k in tables if k not in set(large_tables)]
        shared_small = ((len(small_tables) > 1 or bool(direct)) and (isinstance(c, CodeChoice) or c == "int8row") and multi_gpu)
        encoded = 0
        stripes_done_here = 0
        with clock.phase("rounding"):
            if direct:
                log("--low-disk-noresume: interrupted direct tables may need re-encoding")
            for k in _table_jobs(direct, tstore.dir, shared=multi_gpu and bool(direct), worker_state=worker_state,
                                 lock_name=".direct-table-locks"):
                path = low_disk.safe(tstore.dir / f"{table_key(k, unique_leaf)}.pt")
                if path.exists():
                    continue
                tstore.before()
                shape = tuple(map(int, arch.ck.shape(k)))
                row_b = table_packed_row_bytes(shape[1], c)[1]
                ranges = (_table_stripe_ranges(shape[0], row_b) if is_striped_table(arch, k, c)
                          else [(0, shape[0])])
                direct_tables.encode(path, Path(a.out), k, shape, c, _make_table_row_reader(arch, k, dev),
                                     ranges, file_names, dev, snapshot=getattr(a, "format", None))
                encoded += 1
            # 1. Giant 2-D tables (>= 512 MiB packed): disk-backed row-sharded stripes across ALL GPUs (< 0.5 GiB RAM)
            if large_tables:
                from fitq.convert.runtime import stripes
                plans = {}
                stripe_items: list[tuple[str, str, int, int, int, int, int, str, Path, Path, Path]] = []
                large_meta: list[tuple[str, str, int, int, str, Path, Path, Path]] = []
                for k in large_tables:
                    key = table_key(k, unique_leaf)
                    pt_path = tstore.dir / f"{key}.pt"
                    if pt_path.exists():
                        if multi_gpu and not plan_sidecar_path(pt_path).exists():
                            saved = torch.load(pt_path, map_location="cpu", weights_only=False)
                            if not isinstance(saved, PrepackedRecord) or saved.name != k:
                                raise ValueError(f"unexpected table part for {k}")
                            write_plan_sidecar(pt_path, [saved], file_names)
                            del saved
                        continue
                    sh = arch.ck.shape(k)
                    R, d = int(sh[0]), int(sh[1])
                    data_key, row_b = table_packed_row_bytes(d, c)
                    s_path, d_path = _ensure_preallocated_table_files(tstore.dir, key, data_key, R * 2, R * row_b)
                    s_dir = tstore.dir / f"{key}.stripes"
                    s_dir.mkdir(parents=True, exist_ok=True)
                    ranges = _table_stripe_ranges(R, row_b)
                    identity = stripes.plan(s_dir, k, (R, d), c.describe() if isinstance(c, CodeChoice) else c,
                                            (s_path, d_path), ranges)
                    plans[k] = (identity, ranges, row_b)
                    large_meta.append((k, key, R, d, data_key, s_path, d_path, s_dir))
                    for s_idx, (r0, r1) in enumerate(ranges):
                        stripe_items.append((k, key, R, d, s_idx, r0, r1, data_key, s_path, d_path, s_dir))
                can_share_stripes = multi_gpu and hasattr(os, "pwrite")
                if worker_state is None and stripe_items:
                    log(f"tables: encoding {len(large_meta)} large table(s) ({len(stripe_items)} stripes total)")
                readers: dict[str, object] = {}
                role_lbl = "lead" if worker_state is None else "worker"
                for k, key, R, d, s_idx, r0, r1, data_key, s_path, d_path, s_dir in _table_jobs(
                    stripe_items, tstore.dir, shared=can_share_stripes, worker_state=worker_state,
                    lock_name=".table-stripe-locks",
                ):
                    pt_path = tstore.dir / f"{key}.pt"
                    identity = plans[k][0]
                    if pt_path.exists() or stripes.receipt(s_dir, s_idx, (r0, r1), identity) is not None:
                        continue
                    tstore.before()
                    t_st = time.time()
                    if k not in readers:
                        readers[k] = _make_table_row_reader(arch, k, dev)
                    hashes = [hashlib.sha256(), hashlib.sha256()]
                    encode_table_stripe_to_files(
                        k, (R, d), r0, r1, readers[k], c,
                        scale_path=s_path, data_path=d_path, role="table", device=dev, stripe_hashes=hashes,
                    )
                    stripes.receipt(s_dir, s_idx, (r0, r1), identity, [h.hexdigest() for h in hashes])
                    stripes_done_here += 1
                    n_tot_st = len(plans[k][1])
                    n_done_st = sum(1 for _ in s_dir.glob("s*.done"))
                    log(f"{role_lbl}: table {key} stripe {s_idx + 1}/{n_tot_st} ({n_done_st}/{n_tot_st} done, {time.time() - t_st:.1f}s)")
                if worker_state is None:
                    pending_large = [
                        item for item in large_meta
                        if not (tstore.dir / f"{item[1]}.pt").exists()
                    ]
                    t_fin = time.time()
                    digests: dict[str, str] = {}
                    if len(pending_large) > 1:
                        from concurrent.futures import ThreadPoolExecutor

                        def _digest_one(item):
                            k_i, _key_i, R_i, _d_i, _dk_i, sp_i, dp_i, sd_i = item
                            ident_i, rng_i, rb_i = plans[k_i]
                            return k_i, stripes.checked_digest(sd_i, ident_i, rng_i, (sp_i, dp_i), (2, rb_i), R_i)

                        with ThreadPoolExecutor(max_workers=min(len(pending_large), 4), thread_name_prefix="fitq-tbl-sha") as dpool:
                            for k_i, dig_i in dpool.map(_digest_one, pending_large):
                                digests[k_i] = dig_i
                    for k, key, R, d, data_key, s_path, d_path, s_dir in pending_large:
                        pt_path = tstore.dir / f"{key}.pt"
                        identity, ranges, row_b = plans[k]
                        pre_dig = digests.get(k)
                        trec = finalize_disk_table_record(
                            k, (R, d), c, scale_path=s_path, data_path=d_path, role="table", names=file_names,
                            verified_digest=(
                                (lambda _d=pre_dig: _d)
                                if pre_dig is not None
                                else (lambda _sd=s_dir, _id=identity, _rg=ranges, _sp=s_path, _dp=d_path, _rb=row_b, _R=R:
                                      stripes.checked_digest(_sd, _id, _rg, (_sp, _dp), (2, _rb), _R))
                            ),
                        )
                        tstore.save(key, trec)
                        dp_tmp = tstore.dir / f"{key}.pt.diskparts.{os.getpid()}.tmp"
                        dp_tmp.write_text(json.dumps([s_path.name, d_path.name]), encoding="utf-8")
                        os.replace(dp_tmp, Path(str(pt_path) + ".diskparts.json"))
                        if isinstance(trec, PrepackedRecord) and pt_path.is_file():
                            write_plan_sidecar(pt_path, [trec], file_names)
                        shutil.rmtree(s_dir, ignore_errors=True)
                        del trec
                        encoded += 1
                    if pending_large:
                        log(f"tables: verified & finalized {len(pending_large)} large table(s) in {time.time() - t_fin:.1f}s")

            # 2. Regular/small tables (< 512 MiB packed): original per-table path
            for k in _table_jobs(small_tables, tstore.dir, shared=shared_small, worker_state=worker_state):
                key = table_key(k, unique_leaf)
                pt_path = tstore.dir / f"{key}.pt"
                if pt_path.exists():
                    # A process can stop after committing a part but before its sidecar.
                    if shared_small and not plan_sidecar_path(pt_path).exists():
                        saved = torch.load(pt_path, map_location="cpu", weights_only=False)
                        if not isinstance(saved, PrepackedRecord) or saved.name != k:
                            raise ValueError(f"unexpected table part for {k}")
                        write_plan_sidecar(pt_path, [saved], file_names)
                        del saved
                    continue
                tstore.before()
                sh = arch.ck.shape(k)
                if len(sh) == 2:
                    trec = encode_table_streamed(
                        k, (int(sh[0]), int(sh[1])), _make_table_row_reader(arch, k, dev), c,
                        role="table", device=dev, prepack=True, names=file_names,
                    )
                else:
                    E = arch.ck.get(k).to(dev)
                    if isinstance(c, CodeChoice):   # packedrow
                        trec, _ = packed_rows(k, E, role="table", device=dev, choice=c, need_recon=False)
                    elif c == "int8row":
                        trec, _ = int8_rows(k, E, role="table")
                    else:
                        raise ValueError(f"unsupported table mode {c!r} for {k}")
                    del E
                    trec = pack_record(trec, file_names)
                tstore.save(key, trec)
                if isinstance(trec, PrepackedRecord) and pt_path.is_file():
                    write_plan_sidecar(pt_path, [trec], file_names)
                del trec
                encoded += 1
        stripe_note = f", {stripes_done_here} row stripes encoded here" if stripes_done_here else ""
        log(f"n-gram table: {len(tables_all)} shards as {a.table}, {encoded} encoded here{stripe_note}")
    return unique_leaf


def _default_write_procs(ncores: int, avail_ram_bytes: int) -> tuple[int, int]:
    """Choose default WritePool (procs, threads) bounded by both CPU cores and available host RAM.

    Each worker holds PyTorch + shard packing buffers (~4-6 GiB RSS), so capping by available RAM
    (reserving 6 GiB for the parent/OS and 8 GiB per worker) avoids swap spikes on 16-32 GiB hosts
    while keeping full 12x2 parallelism on high-RAM workstations and servers.
    """
    avail_gib = max(0.0, float(avail_ram_bytes)) / float(1 << 30)
    ram_cap = max(1, int((avail_gib - 6.0) // 8.0))
    procs = min(12, max(1, int(ncores)) // 2, ram_cap)
    return (procs, 2) if procs > 1 else (1, 1)


def assemble_and_write(
    *,
    a,
    arch,
    st,
    tables: list[str],
    tbl_unique_leaf: bool,
    work: Path,
    tdir: Path,
    capd: Path,
    folder: Path,
    out: Path,
    todo: list[int],
    partial: bool,
    ends_too: bool,
    par: int,
    streams: dict,
    ctx,
    choice,
    rec: dict,
    role_choice: dict,
    width_choice: dict,
    mtp_choice,
    head_choice,
    prot,
    state: dict,
    sig: str,
    model_id: dict,
    text: dict,
    cov: dict,
    model_sums,
    trim,
    precision: dict,
    hsrc,
    clock,
    dev: str,
    t0: float,
    chunk_store_cls,
    shared_chunk_store_cls,
    embedding_record,
    atomic_write_json,
    log,
    verify_prepacked: bool = False,
    hout_dir: Path | None = None,
    hout_internal: bool = False,
    free_bytes_override: int | None = None,
    same_fs_override: bool | None = None,
    ends: dict | None = None,
    on_head_done=None,
    on_done=None,
    layer_files: list[Path] | None = None,
    extra_meta: dict | None = None,
    skip_work_cleanup: bool = False,
) -> None:
    """Quantize ends (lm_head + embedding) if not precomputed, assemble metadata/sidecars, write FITQ 2.0 checkpoint, and verify."""
    from fitq.convert.ends import convert_ends
    from fitq.convert.protect import table as protect_table

    if not (Path(a.model) / "LICENSE").is_file():
        log(f"WARNING: {a.model} has no LICENSE file: the output folder will carry none (check the model license "
            f"requirements for redistribution)")
    if ends is None:
        with clock.phase("rounding"):
            head_store = shared_chunk_store_cls("HEAD", lead=True) if a.expert_workers else chunk_store_cls("HEAD")
            ends = (convert_ends(arch, streams.get("base"), par, ctx, a, log, head_choice=head_choice,
                                 store=head_store, emb_rec=embedding_record(),
                                 head_cap_dir=(capd / "HEAD.dshards") if a.expert_workers else None,
                                 sig=sig) if ends_too
                    else {"records": [], "stats": {}})
            if ends_too:
                atomic_write_json(work / "layers" / "HEAD.done", {"sig": sig, "done": True})
                if on_head_done is not None:
                    on_head_done()
    ends["records"] = list(_as_shipped(arch.ck, ends["records"]))
    from fitq.convert.enc.pmvit import clear_workspaces
    clear_workspaces()
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
    # Only functions of the inputs go into the file (identical conversions produce identical files);
    # host, GPU, and timings go into the work directory's run.json.
    stats = {k: {kk: vv for kk, vv in v.items() if kk != "sec"} for k, v in (state["stats"] | ends["stats"]).items()}
    if fp32_ieee(set_=False) != precision:
        raise SystemExit("fp32 precision settings changed during the conversion")
    meta = dict(converter=converter_version(), signature_inputs=state["inputs"], signature_sha256=sig,
                recipe=rec, code=choice.describe(), model=model_id, text=pathfree(text), coverage=pathfree(cov),
                hout=state["hout"], seeds={"rotation": a.seed, "hout_labels": a.hout_seed},
                rotation={"rht": True, "had_block_in": a.rot_in_max, "had_block_out": a.rot_out_max,
                          **({"had_block_in_sharded": int(a.rot_in_sharded_max)}
                             if getattr(a, "rot_in_sharded_max", None) is not None else {})},
                stats=stats, num_experts=st.value(arch.tc, "num_experts"),
                experts_per_token=st.value(arch.tc, "experts_per_token"),
                activation_route="a8",   # SPEC §9.2: A8 arithmetic; engines may run A16
                partial=(dict({"layers": sorted(todo)}, **({"ends": True} if a.with_ends else {})) if partial
                         else None),
                model_sums=model_sums,                         # checkpoint matched checksum record
                **({"trim": trim} if trim else {}),            # cut checkpoint marker
                source_files=source_files_meta(a.model))       # source files copied beside fitq_manifest.json
    meta["snapshot"] = a.format
    if extra_meta:
        meta.update(extra_meta)
    from fitq.convert.a8 import A8_BLOCK_SIZE_20
    meta["a8_block_size"] = A8_BLOCK_SIZE_20
    shard_gb = float(getattr(a, "shard_gb", 0.0) or 0.0)
    if shard_gb < 0.0 or not math.isfinite(shard_gb):
        raise SystemExit(f"--shard-gb {shard_gb!r}: must be a finite number >= 0")
    shard_bytes = int(round(shard_gb * float(1 << 30))) if shard_gb > 0.0 else 0
    file_names = Names.of(st.record_names())
    meta["names"] = file_names.as_dict()
    if getattr(a, "clean_dead", "none") != "none":
        from fitq.convert.clean_dead import FEATURE, bpw_line, rule_lines, stored_bpw, summary_from_stats, written_summary
        ragged = summary_from_stats(stats, file_names)
        cd_written = dict(mode=a.clean_dead, **written_summary(stats, file_names))
        if ragged is not None:   # only a file with a narrower expert needs a reader that knows the feature
            meta[FEATURE] = ragged
            meta["required_features"] = sorted(set(meta.get("required_features") or ()) | {FEATURE})
    for line in protect_table(stats):   # --protect: what was protected, at what width, at what cost (estimate)
        log(f"protect: {line}")
    if prot is not None and prot.mode == "off" and prot.would:   # --protect off: what the auto rule would have done
        for line in protect_table(prot.would):
            log(f"would protect (auto rule, this job): {line}")
    prot_exact = exact_stored(stats, width_choice)
    if a.stop_before_write and dev != "cpu":   # release the GPU: the rest is disk and CPU (rerun with --device cpu)
        log("rounding complete; stopping before the write (exit 4): rerun the same command with --device cpu")
        sys.exit(4)
    # Reclaim finished scratch (streams, capture, internal hout) strictly BEFORE DirectWriter writes output shards.
    _reclaim_pre_assembly_scratch(
        work=work,
        tdir=tdir,
        capd=capd,
        folder=folder,
        model_dir=Path(a.model),
        streams=streams,
        hsrc=hsrc,
        hout_dir=hout_dir,
        hout_internal=hout_internal,
        round_from=getattr(a, "round_from", None),
        record_to=getattr(a, "record_to", None),
        keep_work=bool(a.keep_work),
        partial=bool(partial),
        log=log,
    )
    with clock.phase("writing"):
        folder.mkdir(parents=True, exist_ok=True)
        src_files = dict(meta["source_files"])   # model's own files, copied byte-exact from source directory
        v2_config_bytes: bytes | None = None
        if "config.json" in src_files:
            v2_config_bytes = render_config_with_quantization_config(
                (Path(a.model) / "config.json").read_bytes(),
                snapshot=a.format,
                manifest=MANIFEST_NAME,
            )
            src_files["config.json"] = {
                "bytes": len(v2_config_bytes),
                "sha256": hashlib.sha256(v2_config_bytes).hexdigest(),
            }
            meta["source_files"] = dict(src_files)

        def _publish_source_files() -> None:
            if v2_config_bytes is None:
                copy_source_files(a.model, folder, src_files)
            else:
                non_cfg = {k: v for k, v in src_files.items() if k != "config.json"}
                from fitq.convert.runtime.atomic import atomic_write_bytes

                copy_source_files(a.model, folder, non_cfg)
                atomic_write_bytes(folder / "config.json", v2_config_bytes)
                check_source_files({"source_files": src_files}, str(folder), folder)

        stats_extra = None
        if getattr(a, "text", None):
            tman = Path(a.text) / "manifest.json"
            if tman.is_file():
                try:
                    dh = json.loads(tman.read_text(encoding="utf-8")).get("calib_doc_hashes")
                    if isinstance(dh, list) and dh:
                        stats_extra = {"calib_doc_hashes": sorted({str(x) for x in dh if isinstance(x, str) and x})}
                except Exception:
                    pass
        dead = dead_neurons.Report(log, work)
        expert_fired.collect(work, dead)
        if dead.totals() is not None:   # absent when no routed expert has a dead or never-fired neuron
            for line in dead.lines():
                log(line)
            stats_extra = {**(stats_extra or {}), "dead_neurons": dead.totals()}
        meta["source_files"] = dict(
            src_files, **{STATS_NAME: write_stats_sidecar(folder, meta.pop("stats"), extra=stats_extra)}
        )
        files = (
            list(layer_files)
            if layer_files is not None
            else (
                [work / "layers" / f"L{l:03d}.pt" for l in todo]
                + ([work / "layers" / "MTP.pt"] if (ends_too and arch.has_mtp and mtp_choice is not None) else [])
            )
        )
        tparts = ([work / "layers" / "TABLE.parts" / f"{table_key(k, tbl_unique_leaf)}.pt" for k in tables]
                  if ends_too and a.table != "exact" else [])

        def _resolve_deletable_sources(planned_bytes: int) -> set[Path]:
            policy, free_b, _same_fs = _resolve_assembly_disk_policy(
                layers_dir=work / "layers",
                out_dir=out.parent,
                planned_bytes=planned_bytes,
                low_disk=bool(getattr(a, "low_disk", False)),
                keep_work=bool(a.keep_work),
                partial=bool(partial),
                save_orig=False,
                fingerprint=bool(a.fingerprint),
                free_bytes_override=free_bytes_override,
                same_fs_override=same_fs_override,
            )
            if policy == "fail":
                assert free_b is not None
                raise InsufficientDiskError(_format_low_disk_error(free_b, planned_bytes, work / "layers"))
            if policy != "delete":
                return set()
            log(_format_low_disk_warning(free_b, planned_bytes))
            layers_root = (work / "layers").resolve()
            out_set: set[Path] = set()
            for p in files + tparts:
                try:
                    pres = p.resolve()
                except OSError:
                    continue
                if pres == layers_root or not pres.is_relative_to(layers_root):
                    continue
                out_set.add(p)
            return out_set

        from fitq.convert.vision_cache import PreQuantizedVisionIndex, VisionRecordCache
        vision_cache = VisionRecordCache(file_names, spill_dir=tdir / ".vision_cache")
        pre_vision = PreQuantizedVisionIndex(work / "layers" / "VISION.parts", sig=sig, mode=a.vision)

        def main_records(file_names_fn):
            """--write-procs > 1: records outside the work-directory files (WritePool handles file sources)."""
            yield from ends["records"]
            names_done = set(file_names_fn()) | {getattr(r, "name", None) for r in ends["records"]} | (
                set(tables) if tparts else set())
            yield from exact_records(names_done)

        def exact_records(names_done):
            # Every checkpoint tensor is accounted for: quantised (records), or exact by its role
            vision_rots = None
            for k in sorted(arch.ck.map):
                role, kind = st.classify(k)
                if a.mtp == "omit" and role in ("mtp", "mtp_experts", "mtp_fc"):
                    continue   # --mtp omit: all mtp.* tensors omitted (external drafter; 0 MTP tensors written)
                if a.vision == "omit" and role == "vision":
                    continue   # --vision omit: all vision-tower tensors omitted (text-only file)
                if a.mtp in ("asshipped", "exact") and role in ("mtp", "mtp_experts", "mtp_fc"):
                    kind = "exact"   # --mtp exact / asshipped: the MTP block as shipped (per-expert tensors too)
                if role == "table":
                    kind = a.table
                if role_choice.get(role) == "exact" or k in prot_exact or f"{k}.weight" in prot_exact:
                    kind = "exact"   # --role-code ROLE=exact / --protect: tensor as shipped (not rounded in layers)
                if partial:   # a layer set: exact tensors of those layers (+ with --with-ends everything outside them)
                    if _skip_partial_tensor(
                        k, role, kind, layer_re=st.layer_re, todo=todo, with_ends=bool(a.with_ends),
                    ):
                        continue
                if kind == "exact":
                    if k in names_done:
                        continue
                    names_done.add(k)
                    if role == "vision" and a.vision != "exact":
                        if k in vision_cache:
                            yield from vision_cache.get(
                                k, verify_bytes=(not w.verify_prepacked), consume=True,
                            )
                        else:
                            raw_v = pre_vision.pop(k)
                            if raw_v is None:
                                if vision_rots is None and a.vision not in ("int8", "int8row", "plain8"):
                                    from fitq.format.hadamard import DEFAULT_ROT_IN_MAX_20, Rotations
                                    vdev = a.device if getattr(a, "device", None) in ("cpu", "cuda", "mps") or str(getattr(a, "device", "")).startswith("cuda:") else ("cuda" if torch.cuda.is_available() else "cpu")
                                    vision_rots = Rotations(int(getattr(a, "seed", 0)), vdev, DEFAULT_ROT_IN_MAX_20, None)
                                raw_v = vision_records(
                                    k, arch.ck.get(k), a.vision, rots=vision_rots, starts=effective_starts(a),
                                )
                            # before store(), which packs: tensors in memory, because it can't pack a stream
                            yield from vision_cache.store(k, _as_shipped(arch.ck, raw_v, stream=False))
                    else:
                        exact_role = "mtp" if role in ("mtp_experts", "mtp_fc") else role
                        if shipped := _block_float_streams(arch.ck, k, exact_role):
                            names_done.update(r.name for r in shipped)
                            yield from shipped
                            continue
                        stream = _exact_stream(arch.ck, k, exact_role)
                        if stream is not None:
                            yield stream
                            continue
                        t_exact = arch.ck.get(k)
                        if (
                            hasattr(arch.ck, "blockfp")
                            and arch.ck.blockfp(k) is not None
                            and t_exact.dtype == torch.float32
                        ):
                            t_bf16 = t_exact.to(torch.bfloat16)
                            if bool(torch.isfinite(t_bf16).all()):
                                t_exact = t_bf16
                        yield ExactTensor(
                            name=k,
                            tensor=t_exact,
                            role=exact_role,
                        )
                elif role in ("experts", "mtp_experts"):
                    continue    # fused / per-expert source tensors: stored per expert, gate and up stacked
                elif (k not in names_done
                      and not (not k.endswith(".weight") and f"{k}.weight" in names_done)
                      and not (role == "head" and arch.tied)):
                    raise RuntimeError(f"checkpoint tensor {k} (role {role}, kind {kind}) was not written")

        from fitq.convert.runtime import low_disk
        journaled = low_disk.active(work, sig, getattr(a, "low_disk", False) and not
                                    (partial or a.keep_work or a.fingerprint))
        if not journaled and verify_prepacked and state.get("phase") == "write" and not (folder / MANIFEST_NAME).exists():
            # Clean up uncommitted partial shards/index left if an earlier run crashed mid-DirectWriter.finish().
            from fitq.format.writer import find_existing_checkpoint_files

            for stale_out in find_existing_checkpoint_files(folder):
                if stale_out.name != MANIFEST_NAME and stale_out.is_file():
                    stale_out.unlink(missing_ok=True)
        # Written once (no spool): prepacked sources skip pass-1 payload read & double pack/hash; verify_prepacked=False
        # trusts records just packed by save_prepacked_source in this process, while resumed runs re-verify disk blobs.
        w = DirectWriter(
            out, file_names, verify_prepacked=verify_prepacked, shard_bytes=shard_bytes, defer_exact_hash=True,
        )
        t_w = time.time()
        if a.write_procs is None:   # default: up to 12 processes x 2 threads, bounded by cores and available host RAM
            from fitq.convert.runner import available_host_ram_bytes
            ncores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
            avail_b = available_host_ram_bytes()
            a.write_procs, a.write_threads = _default_write_procs(ncores, avail_b)
            log(f"write pool default: {a.write_procs} processes x {a.write_threads} threads on {ncores} cores "
                f"({avail_b / 2 ** 30:.0f} GiB host RAM available)")
        wstats = None
        try:
            if journaled:
                ncores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
                j_workers = max(1, min(int(a.write_procs or 1), int(ncores)))
                log(f"--low-disk-noresume mode active: shard-batched journaled assembly ({j_workers} worker(s))")
                journal = low_disk.Journal(work, folder, sig)
                w.verify_prepacked = True
                names = set()
                for f in files + tparts:
                    names.update(journal.plan(w, f))
                w.plan_many(main_records(lambda: names), workers=j_workers)
                try:
                    _publish_source_files()
                    w.begin(meta, journal=journal)
                    if not journal.ready:
                        journal.transfer(w, workers=j_workers)
                        journal.put_inline_many(w, files + tparts, workers=j_workers)
                        w.put_many(main_records(lambda: names), workers=j_workers)
                        w.finish()
                finally:
                    w.abort()
            elif a.write_procs == 1:
                from fitq.format.writer import plan_file, put_file

                planned_files = {}
                names_done = set()
                for f in files:
                    planned_files[f], attrs = plan_file(w, f)
                    names_done.update(attrs)
                for r in ends["records"]:
                    w.plan(r)
                    names_done.add(getattr(r, "name", None))
                for k, tp in zip(tables, tparts):
                    planned_files[tp], _ = plan_file(w, tp)
                    names_done.add(k)
                # exact_records adds each yielded key. Keep the write pass independent.
                w.plan_many(exact_records(names_done.copy()))
                log(f"writing: {len(w.entries)} tensors planned ({time.time() - t_w:.0f}s)")
                try:
                    w.begin(meta)
                    planned_out_b = int(w.total) + sum(int(s["bytes"]) for s in w.shards_meta)
                    try:
                        deletable = _resolve_deletable_sources(planned_out_b)
                    except InsufficientDiskError:
                        w.abort()
                        w.tmp.unlink(missing_ok=True)
                        for stmp in w.shard_tmps:
                            stmp.unlink(missing_ok=True)
                        raise
                    _publish_source_files()
                    if deletable:
                        # Use the same verified, fsynced source writes and space checks
                        # as the pool. Preserve the serial pass-one tensor order.
                        from fitq.format.disk_credits import disk_waves
                        from fitq.format.writer import _put_source

                        sources = files + tparts
                        by_index = [planned_files[f] for f in sources]
                        remove = {i for i, f in enumerate(sources) if f in deletable}
                        for wave in disk_waves(w, sources, by_index, remove, [0] * len(sources), 0, 1):
                            i = wave[0]
                            plan = {n: (w.entries[n], w.sizes[n], w.hashes[n], w.offs[n], w.shard_map[n])
                                    for n in by_index[i]}
                            for name in _put_source(sources[i], w.shard_tmps, w.base, plan, {}, w.names, True, i in remove):
                                w.put_done(name)
                    else:
                        for f in files:
                            put_file(w, f, planned_files[f])
                    for r in ends["records"]:
                        w.put(r)
                    if not deletable:
                        for tp in tparts:
                            put_file(w, tp, planned_files[tp])
                    w.put_many(exact_records(names_done))
                    w.finish()
                finally:
                    w.abort()
            else:
                ncores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
                if a.write_procs * a.write_threads > ncores:
                    raise SystemExit(f"--write-procs {a.write_procs} x --write-threads {a.write_threads} > the {ncores} cores "
                                     f"this process may use")
                try:
                    with WritePool(w, files + tparts, a.write_procs, a.write_threads) as pool:
                        pool.plan(main_records)
                        log(f"writing: {len(w.entries)} tensors planned ({time.time() - t_w:.0f}s, {a.write_procs} "
                            f"processes x {a.write_threads} threads)")
                        log(f"write pool {pool.summary('plan')}")
                        w.begin(meta)
                        planned_out_b = int(w.total) + sum(int(s["bytes"]) for s in w.shards_meta)
                        try:
                            deletable = _resolve_deletable_sources(planned_out_b)
                        except InsufficientDiskError:
                            w.abort()
                            w.tmp.unlink(missing_ok=True)
                            for stmp in w.shard_tmps:
                                stmp.unlink(missing_ok=True)
                            raise
                        _publish_source_files()
                        pool.put(main_records, delete_sources=(deletable if deletable else False))
                        log(f"write pool {pool.summary('put')}")
                        wstats = pool.stats
                    w.finish()
                finally:
                    w.abort()
        finally:
            pre_vision.close()
            vision_cache.close()
    clock.progress(complete=not partial)
    if not partial:
        try:
            from fitq.convert.model_card import write_model_card

            mc_path = write_model_card(folder, source_model_dir=Path(a.model))
            if mc_path is not None:
                log(f"wrote model card: {mc_path.name}")
        except Exception as exc:
            log(f"WARNING: failed to write auto-generated README.md: {exc}")
    if on_done is not None:
        on_done()
    if w.shards_meta:
        tot_out_b = out.stat().st_size + sum(int(s["bytes"]) for s in w.shards_meta)
        out_label = out.name
        log(f"wrote {folder}: {out_label} + {len(w.shards_meta)} shard(s) ({tot_out_b / 1e9:.3f} GB total) "
            f"+ {len(meta['source_files'])} model files")
    else:
        tot_out_b = out.stat().st_size
        log(f"wrote {folder}: {out.name} ({tot_out_b / 1e9:.3f} GB) + {len(meta['source_files'])} model files")
    if getattr(a, "clean_dead", "none") != "none":   # what this conversion kept and wrote
        cd_written.update(written_weight_file_bytes=int(tot_out_b), **stored_bpw(w.entries))
        log(f"clean-dead {a.clean_dead}: {cd_written['expert_weights_written']} of {cd_written['expert_weights']} "
            f"routed-expert weights written ({cd_written['experts_narrowed']} of {cd_written['experts']} experts "
            f"narrower); weight files {tot_out_b} bytes")
        for line in [bpw_line(a.clean_dead, cd_written), *rule_lines(a.clean_dead, cd_written.get("rule"))]:
            log(line)
    log(clock.summary())
    from fitq.convert.runtime.preflight import collect_toolchain_metadata
    if not skip_work_cleanup:
        atomic_write_json(work / "run.json", dict(
            converter=converter_version(), deploy=deploy_record(), host=platform.node(),
            toolchain=collect_toolchain_metadata(),
            gpu=torch.cuda.get_device_name(0) if dev.startswith("cuda") else None, seconds_this_job=time.time() - t0,
            write_procs=a.write_procs, write_threads=a.write_threads if a.write_procs > 1 else None,
            write_pool=wstats if a.write_procs > 1 else None,
            paths=dict(model=a.model, text=a.text, coverage=a.coverage, hout=a.hout or
                       (str(work / "hout") if hsrc is not None and not getattr(a, "hout_legacy", None) else getattr(a, "hout_legacy", None)), out=str(out),
                       work=str(work), transient=str(tdir)),
            clock=clock.d, stats=state["stats"] | ends["stats"], quality={}, pipeline=a.pipeline,
            **({"clean_dead": cd_written} if getattr(a, "clean_dead", "none") != "none" else {}),
            capture_spill=a.capture_spill, capture_shards=a.capture_shards), indent=1, default=str)
        _cleanup_work_after_verify(
            out, folder, work, tdir,
            keep_work=(a.keep_work or getattr(a, "defer_work_cleanup", False) or partial or a.fingerprint),
            log=log, args=a,
        )


def _cleanup_work_after_verify(out: Path, folder: Path, work: Path, tdir: Path | None = None,
                               keep_work: bool = False, log=print, *, args=None, extra_paths=()) -> bool:
    """Verify final FITQ 2.0 checkpoint is readable and complete, then remove the work directory unless keep_work is True.
    Retain work on verification failure or if it contains inputs or outputs. Returns True if removed."""
    if keep_work:
        return False
    target = (out / "fitq_manifest.json") if out.is_dir() else out
    if not target.is_file() or target.stat().st_size < 16:
        raise RuntimeError(f"{out}: post-write verification failed (missing or truncated); work dir {work} retained")
    with fitq_read(target) as verified:
        if not verified.tensors:
            raise RuntimeError(f"{out}: post-write verification failed (0 tensors); work dir {work} retained")
    protected = [folder, *extra_paths]
    for name in ("model", "text", "model_settings", "width_map", "round_from", "record_to"):
        if path := getattr(args, name, None):
            protected.append(Path(path))
    if getattr(args, "coverage", None) not in (None, "auto", "none", "legacy-tail"):
        protected.append(Path(args.coverage))
    if getattr(args, "hout", None) and not getattr(args, "hout_internal", False):
        protected.append(Path(args.hout))
    if _path_overlaps(work, protected):
        log(f"work dir {work} is unsafe to remove or contains inputs or outputs; retained")
        return False
    clean_transient = tdir is not None and not _path_overlaps(tdir, protected + [work])
    shutil.rmtree(work)
    if clean_transient:
        tcs = tdir / "capshard"
        if tcs.is_dir():
            from fitq.convert.runtime import capshard as _capshard
            for sub_d in list(tcs.iterdir()):
                if sub_d.is_dir():
                    _capshard.cleanup_accum(sub_d)
        for sub in ("streams", "capture", "capshard", "hout_work"):
            if (tdir / sub).is_dir():
                shutil.rmtree(tdir / sub, ignore_errors=True)
        if tdir.is_dir() and not any(tdir.iterdir()):
            tdir.rmdir()
    log(f"cleaned up verified work dir {work} (pass --keep-work to retain)")
    return True
