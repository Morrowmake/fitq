# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Cgroup-aware /dev/shm stream routing, per-layer/per-slice stream reclamation, and fail-closed resume checks.

Owns two complementary storage/memory optimizations without bloating ``driver.py``:
  1. Cgroup-aware ``/dev/shm`` auto-routing: bounds tmpfs stream placement against
     ``min(shm_free * cap_frac, cgroup_headroom * cap_frac, host_avail * cap_frac)`` (with absolute
     reserve floors and a unified-memory guard for shared CPU/GPU SoCs) using cgroup v2
     ``memory.max - (memory.current - inactive_file)`` so ``/dev/shm`` allocations never risk cgroup OOM.
  2. Consumed stream reclamation:
     - Default mode (100% crash-resume safe): punches the consumed input parity immediately AFTER
       ``state.json`` durably commits ``next = step + 1, parity = 1 - par`` (and punches both parities of
       ``pool`` once no later layer or MTP needs it), keeping steady-state stream usage at 1x instead of 2x
       while preserving full crash-resume recoverability and cryptographic stream receipts.
     - ``--low-disk-noresume`` mode: enables in-flight block-aligned input-batch punching inside
       ``RowReader`` so peak stream storage stays near ~1x even during capture (~50% peak reduction),
       recording a fail-closed journal guard that refuses unsafe mid-layer resume.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable

SHM_STREAMS_PREFIX = "fitq-streams-"
SHM_STREAMS_CAP_FRAC = 0.55
SHM_STREAMS_HEADROOM_BYTES = 8 << 30       # >= 8 GiB free left on /dev/shm
SHM_STREAMS_RAM_HEADROOM_BYTES = 16 << 30  # >= 16 GiB free left in cgroup & host RAM
UNIFIED_SHM_CAP_FRAC = 0.20                # conservative cap on unified CPU+GPU memory SoCs
UNIFIED_SHM_RAM_RESERVE_BYTES = 48 << 30   # leave >= 48 GiB for unified GPU weights/Hessians/allocator
LOW_DISK_SHM_PEAK_MULT = 1.25              # conservative peak multiplier when in-flight hole punching works


@dataclass(frozen=True)
class ShmBudgetDecision:
    """Structured decision for whether transient streams/buffers may safely live in ``/dev/shm``."""

    allowed: bool
    required_bytes: int
    budget_bytes: int
    reason: str
    shm_free: int | None
    cgroup_headroom: int | None
    host_avail: int | None
    unified_memory: bool
    cap_frac: float


def _detect_unified_memory(dev=None, *, unified_override: bool | None = None) -> bool:
    if unified_override is not None:
        return bool(unified_override)
    try:
        import torch
        from fitq.convert.runtime.compat import is_unified_memory_device

        if dev is None:
            if not torch.cuda.is_available():
                return False
            return bool(is_unified_memory_device(0))
        d = torch.device(dev)
        if d.type != "cuda" or not torch.cuda.is_available():
            return False
        return bool(is_unified_memory_device(d))
    except Exception:
        return False


def supports_hole_punch(directory: Path) -> bool:
    """Probe whether ``directory`` supports ``fallocate(PUNCH_HOLE | KEEP_SIZE)`` (POSIX/Linux tmpfs/ext4/xfs)."""
    from fitq.convert.runtime.streamio import punch

    d = Path(directory)
    if not d.is_dir():
        return False
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=d, prefix=".fitq-punch-probe-", delete=False) as f:
            tmp = Path(f.name)
            f.write(b"\x01" * 8192)
            f.flush()
        return bool(punch(tmp, 0, 8192))
    except OSError:
        return False
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def probe_cgroup_headroom_bytes(
    *,
    cgroup_v2_max: Path | None = None,
    cgroup_v2_cur: Path | None = None,
    cgroup_v2_stat: Path | None = None,
    cgroup_v1_lim: Path | None = None,
    cgroup_v1_use: Path | None = None,
    cgroup_v1_stat: Path | None = None,
    proc_cgroup_path: Path | None = None,
    cgroup_v2_root: Path | None = None,
    cgroup_v1_mem_root: Path | None = None,
    count_reclaimable_cache: bool = True,
) -> int | None:
    """Return tightest cgroup v2/v1 memory headroom in bytes (discounting reclaimable ``inactive_file``,
    never discounting ``shmem``), or ``None`` when no finite cgroup memory cap applies."""
    from fitq.convert import runner

    candidates: list[int] = []
    explicit_cg = any(p is not None for p in (cgroup_v2_max, cgroup_v2_cur, cgroup_v1_lim, cgroup_v1_use))

    v2_max = runner._CGROUP_V2_MAX_PATH if cgroup_v2_max is None else Path(cgroup_v2_max)
    v2_cur = runner._CGROUP_V2_CUR_PATH if cgroup_v2_cur is None else Path(cgroup_v2_cur)
    v2_stat = (
        Path(cgroup_v2_stat)
        if cgroup_v2_stat is not None
        else ((v2_max.parent / "memory.stat") if count_reclaimable_cache else None)
    )
    if (hr2 := runner._cgroup_headroom(v2_max, v2_cur, v2_stat)) is not None:
        candidates.append(hr2)

    v1_lim = runner._CGROUP_V1_LIM_PATH if cgroup_v1_lim is None else Path(cgroup_v1_lim)
    v1_use = runner._CGROUP_V1_USE_PATH if cgroup_v1_use is None else Path(cgroup_v1_use)
    v1_stat = (
        Path(cgroup_v1_stat)
        if cgroup_v1_stat is not None
        else ((v1_lim.parent / "memory.stat") if count_reclaimable_cache else None)
    )
    if (hr1 := runner._cgroup_headroom(v1_lim, v1_use, v1_stat)) is not None:
        candidates.append(hr1)

    if (not explicit_cg) or proc_cgroup_path is not None:
        candidates.extend(
            runner._proc_self_cgroup_headrooms(
                runner._PROC_CGROUP_PATH if proc_cgroup_path is None else Path(proc_cgroup_path),
                runner._CGROUP_V2_ROOT if cgroup_v2_root is None else Path(cgroup_v2_root),
                runner._CGROUP_V1_MEM_ROOT if cgroup_v1_mem_root is None else Path(cgroup_v1_mem_root),
                "memory.stat" if count_reclaimable_cache else None,
            )
        )
    return min(candidates) if candidates else None


def compute_effective_shm_budget(
    required_bytes: int,
    *,
    shm_root: Path = Path("/dev/shm"),
    dev=None,
    cap_frac: float = SHM_STREAMS_CAP_FRAC,
    shm_headroom_bytes: int = SHM_STREAMS_HEADROOM_BYTES,
    ram_headroom_bytes: int = SHM_STREAMS_RAM_HEADROOM_BYTES,
    shm_reserved_bytes: int = 0,
    shm_free_override: int | None = None,
    cgroup_headroom_override: int | None = None,
    host_avail_override: int | None = None,
    unified_override: bool | None = None,
    cgroup_v2_max: Path | None = None,
    cgroup_v2_cur: Path | None = None,
    cgroup_v2_stat: Path | None = None,
    cgroup_v1_lim: Path | None = None,
    cgroup_v1_use: Path | None = None,
    cgroup_v1_stat: Path | None = None,
    proc_cgroup_path: Path | None = None,
    cgroup_v2_root: Path | None = None,
    cgroup_v1_mem_root: Path | None = None,
    meminfo_path: Path | None = None,
) -> ShmBudgetDecision:
    """Compute effective ``/dev/shm`` budget bounded by ``/dev/shm`` free space, cgroup headroom, and host RAM.

    Effective budget is::

        min(
            min(shm_free * eff_cap_frac, max(0, shm_free - shm_headroom_bytes)),
            min(cgroup_headroom * eff_cap_frac, max(0, cgroup_headroom - eff_ram_reserve)),
            min(host_avail * eff_cap_frac, max(0, host_avail - eff_ram_reserve)),
        )

    where unified-memory devices (e.g. GB10 / DGX Spark, Orin, Thor) tighten ``eff_cap_frac`` to
    ``<= UNIFIED_SHM_CAP_FRAC`` and raise ``eff_ram_reserve`` to ``>= UNIFIED_SHM_RAM_RESERVE_BYTES``.
    """
    from fitq.convert.runner import available_host_ram_bytes

    req = max(0, int(required_bytes))
    is_uni = _detect_unified_memory(dev, unified_override=unified_override)
    eff_cap_frac = min(float(cap_frac), UNIFIED_SHM_CAP_FRAC) if is_uni else float(cap_frac)
    eff_ram_reserve = max(int(ram_headroom_bytes), UNIFIED_SHM_RAM_RESERVE_BYTES) if is_uni else int(ram_headroom_bytes)
    eff_shm_reserve = max(0, int(shm_headroom_bytes))

    shm_base = Path(shm_root)
    if shm_free_override is not None:
        shm_free: int | None = max(0, int(shm_free_override))
    else:
        if not (shm_base.is_dir() and os.access(shm_base, os.W_OK | os.X_OK)):
            return ShmBudgetDecision(
                allowed=False, required_bytes=req, budget_bytes=0, reason="no_shm_dir",
                shm_free=None, cgroup_headroom=None, host_avail=None,
                unified_memory=is_uni, cap_frac=eff_cap_frac,
            )
        try:
            shm_free = max(0, int(shutil.disk_usage(shm_base).free))
        except OSError:
            return ShmBudgetDecision(
                allowed=False, required_bytes=req, budget_bytes=0, reason="no_shm_dir",
                shm_free=None, cgroup_headroom=None, host_avail=None,
                unified_memory=is_uni, cap_frac=eff_cap_frac,
            )

    cg_hr = (
        max(0, int(cgroup_headroom_override))
        if cgroup_headroom_override is not None
        else probe_cgroup_headroom_bytes(
            cgroup_v2_max=cgroup_v2_max, cgroup_v2_cur=cgroup_v2_cur, cgroup_v2_stat=cgroup_v2_stat,
            cgroup_v1_lim=cgroup_v1_lim, cgroup_v1_use=cgroup_v1_use, cgroup_v1_stat=cgroup_v1_stat,
            proc_cgroup_path=proc_cgroup_path, cgroup_v2_root=cgroup_v2_root, cgroup_v1_mem_root=cgroup_v1_mem_root,
            count_reclaimable_cache=True,
        )
    )

    if host_avail_override is not None:
        host_avail: int | None = max(0, int(host_avail_override))
    else:
        host_avail = available_host_ram_bytes(
            meminfo_path=meminfo_path,
            cgroup_v2_max=cgroup_v2_max, cgroup_v2_cur=cgroup_v2_cur,
            cgroup_v1_lim=cgroup_v1_lim, cgroup_v1_use=cgroup_v1_use,
            proc_cgroup_path=proc_cgroup_path, cgroup_v2_root=cgroup_v2_root, cgroup_v1_mem_root=cgroup_v1_mem_root,
            fallback=None, use_sysconf_fallback=True, count_reclaimable_cache=True,
        )
        if host_avail is not None:
            host_avail = max(0, int(host_avail))

    def _cap_of(avail: int, reserve: int) -> int:
        return min(int(avail * eff_cap_frac), max(0, avail - reserve))

    eff_shm_free = max(0, shm_free - max(0, int(shm_reserved_bytes)))
    named_caps: list[tuple[str, int]] = [("exceeds_shm_budget", _cap_of(eff_shm_free, eff_shm_reserve))]
    if cg_hr is not None:
        named_caps.append(("exceeds_cgroup_budget", _cap_of(cg_hr, eff_ram_reserve)))
    if host_avail is not None:
        named_caps.append(("exceeds_host_ram_budget", _cap_of(host_avail, eff_ram_reserve)))

    limiting_reason, budget = min(named_caps, key=lambda kv: kv[1])
    if req <= budget and budget > 0:
        return ShmBudgetDecision(
            allowed=True, required_bytes=req, budget_bytes=budget, reason="ok",
            shm_free=shm_free, cgroup_headroom=cg_hr, host_avail=host_avail,
            unified_memory=is_uni, cap_frac=eff_cap_frac,
        )
    discrete_shm_cap = min(int(eff_shm_free * float(cap_frac)), max(0, eff_shm_free - eff_shm_reserve))
    reason = "unified_guard" if (is_uni and req <= discrete_shm_cap) else limiting_reason
    return ShmBudgetDecision(
        allowed=False, required_bytes=req, budget_bytes=budget, reason=reason,
        shm_free=shm_free, cgroup_headroom=cg_hr, host_avail=host_avail,
        unified_memory=is_uni, cap_frac=eff_cap_frac,
    )


def can_use_shm_for_bytes(
    est_bytes: int,
    *,
    shm_root: Path = Path("/dev/shm"),
    dev=None,
    cap_frac: float = SHM_STREAMS_CAP_FRAC,
    shm_headroom_bytes: int = 4 << 30,
    ram_headroom_bytes: int = SHM_STREAMS_RAM_HEADROOM_BYTES,
    **overrides,
) -> bool:
    """True when ``est_bytes`` fits safely inside both ``/dev/shm`` and cgroup/host RAM budgets."""
    if int(est_bytes) <= 0:
        return False
    dec = compute_effective_shm_budget(
        int(est_bytes),
        shm_root=shm_root,
        dev=dev,
        cap_frac=cap_frac,
        shm_headroom_bytes=shm_headroom_bytes,
        ram_headroom_bytes=ram_headroom_bytes,
        **overrides,
    )
    return dec.allowed


def effective_looped_disk_scratch_bytes(
    total_scratch_bytes: int,
    streams_bytes: int = 0,
    *,
    keep_work: bool = False,
    low_disk: bool = False,
    shm_root: Path | None = None,
    shm_free_override: int | None = None,
    cgroup_headroom_override: int | None = None,
    host_avail_override: int | None = None,
    unified_override: bool | None = None,
    hole_punch_override: bool | None = None,
) -> tuple[int, bool]:
    """Return ``(effective_disk_bytes, streams_in_shm)`` for looped convert scratch preflight.

    When ``driver.py``'s cgroup-aware stream budget allows auto-routing hidden-state streams to
    ``/dev/shm``, subtract ``streams_bytes`` so the disk preflight checks only the on-disk
    ``work/loop`` scratch requirement. Fails closed (keeps full ``total_scratch_bytes``) when
    ``keep_work`` is set, ``FITQ_SHM_STREAMS`` disables tmpfs routing, ``/dev/shm`` is
    unavailable, or ``/dev/shm`` / cgroup / host RAM headroom cannot safely hold the streams.
    """
    from fitq.convert.runtime.workers import multi_host_enabled

    total_b = max(0, int(total_scratch_bytes))
    streams_2p = max(0, min(total_b, int(streams_bytes)))
    work_loop_b = total_b - streams_2p
    if streams_2p <= 0 or keep_work:
        return total_b, False
    if multi_host_enabled() or os.environ.get("FITQ_SHM_STREAMS", "auto").strip().lower() in ("0", "off", "false", "no"):
        return total_b, False
    shm_base = Path("/dev/shm") if shm_root is None else Path(shm_root)
    if shm_free_override is None and not (shm_base.is_dir() and os.access(shm_base, os.W_OK | os.X_OK)):
        return total_b, False
    streams_1p = streams_2p // 2
    can_punch = bool(hole_punch_override) if hole_punch_override is not None else supports_hole_punch(shm_base)
    if low_disk and can_punch:
        required_shm = min(streams_2p, int(streams_1p * LOW_DISK_SHM_PEAK_MULT))
    else:
        required_shm = streams_2p
    dec = compute_effective_shm_budget(
        required_shm,
        shm_root=shm_base,
        shm_free_override=shm_free_override,
        cgroup_headroom_override=cgroup_headroom_override,
        host_avail_override=host_avail_override,
        unified_override=unified_override,
    )
    if dec.allowed:
        return work_loop_b, True
    return total_b, False


def resolve_cgroup_aware_stream_roots(
    *,
    stream_dirs: str | None,
    tdir: Path,
    work: Path,
    sig: str,
    est_stream_bytes: int,
    keep_work: bool = False,
    is_worker: bool = False,
    resumed: bool = False,
    low_disk: bool = False,
    dev=None,
    shm_reserved_bytes: int = 0,
    log: Callable[[str], None] = print,
    shm_root: Path | None = None,
    cap_frac: float = SHM_STREAMS_CAP_FRAC,
    shm_free_override: int | None = None,
    cgroup_headroom_override: int | None = None,
    host_avail_override: int | None = None,
    avail_ram_override: int | None = None,
    unified_override: bool | None = None,
    hole_punch_override: bool | None = None,
    cgroup_v2_max: Path | None = None,
    cgroup_v2_cur: Path | None = None,
    cgroup_v2_stat: Path | None = None,
    cgroup_v1_lim: Path | None = None,
    cgroup_v1_use: Path | None = None,
    cgroup_v1_stat: Path | None = None,
    proc_cgroup_path: Path | None = None,
    cgroup_v2_root: Path | None = None,
    cgroup_v1_mem_root: Path | None = None,
    meminfo_path: Path | None = None,
) -> tuple[dict[int, Path], Path | None]:
    """Resolve 2-parity stream directories, auto-routing to ``/dev/shm/fitq-streams-*`` ONLY when safe
    inside ``/dev/shm``, cgroup ``memory.max``, host RAM, and unified-memory guards.

    Preserves explicit ``--stream-dirs``, existing ``placement.json`` (resume / worker), existing disk
    stream files, ``--keep-work``, and ``FITQ_SHM_STREAMS=0|off|false|no`` contracts verbatim.
    """
    from fitq.convert.runtime.workers import PLACEMENT, multi_host_enabled, stream_roots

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
    if multi_host_enabled() or env_flag in ("0", "off", "false", "no"):
        return stream_roots(None, tdir), None

    shm_base = Path("/dev/shm") if shm_root is None else Path(shm_root)
    if not (shm_base.is_dir() and os.access(shm_base, os.W_OK | os.X_OK)):
        return stream_roots(None, tdir), None

    can_punch = bool(hole_punch_override) if hole_punch_override is not None else supports_hole_punch(shm_base)
    if low_disk and can_punch:
        required_bytes = min(2 * int(est_stream_bytes), int(int(est_stream_bytes) * LOW_DISK_SHM_PEAK_MULT))
    else:
        required_bytes = 2 * int(est_stream_bytes)

    eff_host_override = host_avail_override if host_avail_override is not None else avail_ram_override
    dec = compute_effective_shm_budget(
        required_bytes,
        shm_root=shm_base,
        dev=dev,
        cap_frac=cap_frac,
        shm_reserved_bytes=shm_reserved_bytes,
        shm_free_override=shm_free_override,
        cgroup_headroom_override=cgroup_headroom_override,
        host_avail_override=eff_host_override,
        unified_override=unified_override,
        cgroup_v2_max=cgroup_v2_max, cgroup_v2_cur=cgroup_v2_cur, cgroup_v2_stat=cgroup_v2_stat,
        cgroup_v1_lim=cgroup_v1_lim, cgroup_v1_use=cgroup_v1_use, cgroup_v1_stat=cgroup_v1_stat,
        proc_cgroup_path=proc_cgroup_path, cgroup_v2_root=cgroup_v2_root, cgroup_v1_mem_root=cgroup_v1_mem_root,
        meminfo_path=meminfo_path,
    )
    if not dec.allowed:
        cg_s = f"{dec.cgroup_headroom / (1 << 30):.1f} GiB" if dec.cgroup_headroom is not None else "uncapped"
        host_s = f"{dec.host_avail / (1 << 30):.1f} GiB" if dec.host_avail is not None else "unknown"
        shm_s = f"{dec.shm_free / (1 << 30):.1f} GiB" if dec.shm_free is not None else "unavailable"
        log(
            f"streams: routing to disk ({dec.reason}; need {dec.required_bytes / (1 << 30):.2f} GiB > "
            f"shm/cgroup budget {dec.budget_bytes / (1 << 30):.2f} GiB; "
            f"shm_free={shm_s}, cgroup_headroom={cg_s}, host_avail={host_s}"
            + (", unified=True" if dec.unified_memory else "")
            + ")"
        )
        return stream_roots(None, tdir), None

    from fitq.convert.runtime.ux import make_fitq_shm_dir, write_shm_owner_meta

    tag = hashlib.sha256(f"{Path(work).resolve()}:{sig}".encode()).hexdigest()[:16]
    shm_dir = make_fitq_shm_dir("streams", tag, shm_root=shm_base)
    write_shm_owner_meta(shm_dir, kind="streams")
    cg_s = f", cgroup_headroom {dec.cgroup_headroom / (1 << 30):.1f} GiB" if dec.cgroup_headroom is not None else ""
    log(
        f"streams: auto-routing hidden states ({dec.required_bytes / (1 << 30):.2f} GiB <= "
        f"budget {dec.budget_bytes / (1 << 30):.2f} GiB) to {shm_dir} "
        f"(/dev/shm free {(dec.shm_free or 0) / (1 << 30):.1f} GiB{cg_s})"
    )
    return {0: shm_dir, 1: shm_dir}, shm_dir


# ----------------------------------------------------------------------------------------------------------------------
# Per-layer / per-slice stream reclamation and fail-closed resume verification
# ----------------------------------------------------------------------------------------------------------------------
def file_allocated_bytes(path: Path) -> int:
    """Actual allocated disk/tmpfs bytes for ``path`` (via ``st_blocks * 512`` when available, else ``st_size``)."""
    try:
        st = Path(path).stat()
        blocks = getattr(st, "st_blocks", None)
        if blocks is not None:
            return int(blocks) * 512
        return int(st.st_size)
    except OSError:
        return 0


def stream_allocated_bytes(streams: dict) -> int:
    """Total allocated disk/tmpfs bytes across both parities of all active ``Stream`` objects."""
    total = 0
    for st_obj in streams.values():
        for p in (0, 1):
            total += file_allocated_bytes(st_obj.path(p))
    return total


def reclaim_dead_parity_streams(
    streams: dict,
    dead_parity: int,
    *,
    keep_work: bool = False,
    drop_pool_both: bool = False,
    skip_names: set[str] | frozenset[str] = frozenset(),
) -> int:
    """Punch the consumed input parity ``dead_parity`` across ``streams`` strictly AFTER ``state.json`` commits.

    Keeps ``st_size == st.nbytes`` intact (``FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE``) so existing
    memory maps and sibling workers never observe ``SIGBUS`` or missing files, while immediately returning
    allocated disk blocks / ``/dev/shm`` tmpfs pages to the OS and cgroup accounting.
    When ``drop_pool_both`` is True (no later decoder layer or MTP reads ``pool``), punches both parities of ``pool``.
    """
    if keep_work or not streams:
        return 0
    from fitq.convert.runtime.streamio import punch, tmpfs_keep_warm

    single_parity_bytes = sum(int(getattr(st_obj, "nbytes", 0) or 0) for st_obj in streams.values())
    reclaimed = 0
    dead_p = int(dead_parity)
    live_p = 1 - dead_p
    for name, st_obj in streams.items():
        if name in skip_names:
            continue
        parities = (dead_p, live_p) if (drop_pool_both and name == "pool") else (dead_p,)
        for par in parities:
            p = st_obj.path(par)
            if not p.is_file():
                continue
            # Keep ping-pong tmpfs pages warm when roomy (avoiding per-layer zero-fault + i_rwsem stalls);
            # always punch pool when drop_pool_both=True since pool is permanently retired.
            if not (drop_pool_both and name == "pool") and tmpfs_keep_warm(p, single_parity_bytes):
                continue
            before = file_allocated_bytes(p)
            if punch(p):
                after = file_allocated_bytes(p)
                reclaimed += max(0, before - after)
    return reclaimed


def should_reclaim_input_inflight(
    streams: dict,
    *,
    low_disk: bool,
    keep_work: bool,
    record_to: str | None,
    calib_bs: int,
    long_bs: int,
) -> bool:
    """True when ``--low-disk-noresume`` should punch consumed input batches in-flight during capture.

    Only enabled when at least one active stream spans >= 2 batches (a single-batch stream reaches 2x
    peak before batch 0 completes anyway, so post-commit parity reclaim suffices without breaking retry).
    Skipped on roomy ``tmpfs`` mounts where keeping both parities warm avoids per-batch ``fallocate``
    inode-lock stalls while still protecting tight ``tmpfs`` mounts.
    """
    if not (low_disk and not keep_work and not record_to and streams):
        return False
    from fitq.convert.runtime.streamio import tmpfs_keep_warm

    single_parity_bytes = sum(int(getattr(st_obj, "nbytes", 0) or 0) for st_obj in streams.values())
    paths = [st_obj.path(0) for st_obj in streams.values() if hasattr(st_obj, "path")]
    if paths and all(p.exists() and tmpfs_keep_warm(p, single_parity_bytes) for p in paths):
        return False
    for name, st_obj in streams.items():
        bs_s = max(1, int(long_bs if name == "long" else calib_bs))
        if int(st_obj.N) > bs_s:
            return True
    return False


def record_committed_stream_state(state: dict, step_receipts: dict[str, Any] | None) -> None:
    """Clear any in-flight low-disk input-reclaim guard and record committed active-parity stream receipts."""
    state.pop("stream_input_reclaimed", None)
    if step_receipts is not None:
        state["stream_receipts"] = step_receipts
    else:
        state.pop("stream_receipts", None)


def build_serial_stream_receipts(
    step: int,
    parity: int,
    serial_receipts: dict[str, tuple[int, str]],
    streams: dict,
    *,
    trimmed_names: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any] | None:
    """Package per-stream ``StreamDigest`` receipts written during a serial capture step."""
    if not serial_receipts:
        return None
    out: dict[str, Any] = {}
    for name, (end_row, digest) in serial_receipts.items():
        st_obj = streams.get(name)
        if st_obj is None or not digest:
            continue
        rec_entry: dict[str, Any] = {
            "slices": [[0, int(end_row), str(digest)]],
            "nbytes": int(st_obj.nbytes),
            "n_rows": int(st_obj.N),
        }
        if name in trimmed_names:
            rec_entry["trimmed"] = True
        out[name] = rec_entry
    if not out:
        return None
    return {"step": int(step), "parity": int(parity), "streams": out}


def build_capshard_stream_receipts(
    step: int,
    parity: int,
    plan: dict,
    parts: list[dict],
    streams: dict,
) -> dict[str, Any] | None:
    """Package per-slice ``StreamDigest`` receipts already produced by sharded capture partials."""
    by_name: dict[str, list[list[Any]]] = {}
    trimmed_names: set[str] = set()
    for part in parts:
        j = int(part.get("slice", -1))
        recs = part.get("receipts") or {}
        trimmed_names.update(part.get("trimmed_receipts") or ())
        for name, val in recs.items():
            if name not in plan or name not in streams or j < 0 or j >= len(plan[name]):
                continue
            r0, _r1 = plan[name][j]
            end_row, digest = val
            if end_row is not None and digest:
                by_name.setdefault(name, []).append([int(r0), int(end_row), str(digest)])
    if not by_name:
        return None
    out: dict[str, Any] = {}
    for name, slist in by_name.items():
        st_obj = streams[name]
        slist.sort(key=lambda item: item[0])
        rec_entry: dict[str, Any] = {
            "slices": slist,
            "nbytes": int(st_obj.nbytes),
            "n_rows": int(st_obj.N),
        }
        if name in trimmed_names:
            rec_entry["trimmed"] = True
        out[name] = rec_entry
    return {"step": int(step), "parity": int(parity), "streams": out}


def _digest_file_span(path: Path, start_byte: int, nbytes: int, want: str) -> str | None:
    from fitq.convert.runtime.streamio import StreamDigest

    h = StreamDigest.from_receipt(want)
    use_tree = h is not None
    if h is None:
        h = hashlib.sha256()
    read_chunk = (32 << 20) if use_tree else (4 << 20)
    with path.open("rb") as f:
        f.seek(start_byte)
        left = int(nbytes)
        while left > 0:
            data = f.read(min(left, read_chunk))
            if not data:
                return None
            h.update(data)
            left -= len(data)
    return h.hexdigest()


def verify_active_streams_for_resume(
    streams: dict,
    state: dict,
    *,
    need_trunk: bool,
    ends_too: bool,
    need_mtp_stream: bool,
    need_head_stream: bool,
    last_app: int,
    sidecar_store=None,
) -> None:
    """Fail-closed verification of active-parity stream files on crash-resume (``state['next'] > 0``).

    Refuses loudly when:
      - ``--low-disk-noresume`` had already begun reclaiming input slices for ``state['next']``,
      - Any required active-parity stream file is missing or truncated (``st_size != nbytes``),
      - Any required non-empty stream file has 0 allocated blocks (punched/unwritten sparse hole),
      - Any committed cryptographic stream receipt (``StreamDigest`` or ``carry`` per-row SHA-256) mismatches.
    """
    step = int(state["next"])
    par = int(state["parity"])

    reclaimed_guard = state.get("stream_input_reclaimed")
    if isinstance(reclaimed_guard, dict) and int(reclaimed_guard.get("step", -1)) == step:
        raise SystemExit(
            f"resuming at step {step}: refused because --low-disk-noresume already reclaimed input stream slices "
            f"for parity {reclaimed_guard.get('parity')} before step {step} committed; restart in a new --work directory"
        )

    if need_trunk:
        req_names = list(streams.keys())
        ctx_desc = f"at step {step}"
    elif ends_too:
        req_names = []
        if need_mtp_stream or need_head_stream:
            if "base" in streams:
                req_names.append("base")
            if "long" in streams:
                req_names.append("long")
        if need_mtp_stream and "pool" in streams:
            req_names.append("pool")
        ctx_desc = f"into MTP/lm_head after layer {last_app}"
    else:
        return

    lost = [str(streams[nm].path(par)) for nm in req_names if streams[nm].created[par]]
    if lost:
        raise SystemExit(
            f"resuming {ctx_desc}: its input stream files {lost} did not exist (or had another size): "
            f"the previous layer's rows are lost; give the run's own --transient / --stream-dirs, or convert again in a new work directory"
        )

    receipts_doc = state.get("stream_receipts")
    have_receipts = (
        isinstance(receipts_doc, dict)
        and int(receipts_doc.get("step", -1)) == step
        and int(receipts_doc.get("parity", -1)) == par
        and isinstance(receipts_doc.get("streams"), dict)
    )
    rec_streams = receipts_doc["streams"] if have_receipts else {}

    for nm in req_names:
        st_obj = streams[nm]
        p = st_obj.path(par)
        if st_obj.nbytes <= 0:
            continue
        # Verify compact history-slot streams via their embedded per-row SHA-256 digests.
        if step in getattr(st_obj, "carry", {}):
            from fitq.convert.runtime.carry import verify_partial

            try:
                verify_partial(st_obj, step, par, (0, st_obj.N))
            except (OSError, ValueError) as exc:
                raise SystemExit(
                    f"resuming {ctx_desc}: stream {p} failed history-row integrity check ({exc}); "
                    f"convert again in a new work directory"
                ) from exc
            continue

        entry = rec_streams.get(nm)
        if isinstance(entry, dict):
            if int(entry.get("nbytes", -1)) != int(st_obj.nbytes) or int(entry.get("n_rows", -1)) != int(st_obj.N):
                raise SystemExit(
                    f"resuming {ctx_desc}: stream {p} metadata differs from committed receipt "
                    f"(expected {entry.get('nbytes')} bytes / {entry.get('n_rows')} rows)"
                )
            row_bytes = st_obj.nbytes // max(1, int(st_obj.N))
            slices = entry.get("slices") or []
            if not slices:
                raise SystemExit(f"resuming {ctx_desc}: stream {p} has empty committed receipt")
            is_trimmed = bool(entry.get("trimmed", False))
            sl_trim = None
            tok_bytes = row_bytes // max(1, int(st_obj.h[0].shape[1])) if hasattr(st_obj, "h") else 0
            if is_trimmed:
                from fitq.convert.runtime.streamio import digest_stream_rows, stream_valid_seq_lens

                sl_trim = stream_valid_seq_lens(st_obj)
                if sl_trim is None:
                    raise SystemExit(
                        f"resuming {ctx_desc}: stream {p} has trimmed receipt but no active valid_mask; "
                        f"convert again in a new work directory"
                    )
            for r0, end_row, want in slices:
                r0_i, end_i = int(r0), int(end_row)
                if not (0 <= r0_i <= end_i <= int(st_obj.N)):
                    raise SystemExit(f"resuming {ctx_desc}: stream {p} has out-of-range receipt rows [{r0_i}, {end_i})")
                if is_trimmed:
                    got = digest_stream_rows(p, r0_i, end_i, row_bytes, tok_bytes, str(want), seq_lens=sl_trim)
                else:
                    span_b = (end_i - r0_i) * row_bytes
                    got = _digest_file_span(p, r0_i * row_bytes, span_b, str(want))
                if got != str(want):
                    raise SystemExit(
                        f"resuming {ctx_desc}: stream {p} failed integrity check for rows [{r0_i}, {end_i}) "
                        f"(corrupt, truncated, or punched stream file; convert again in a new work directory)"
                    )
        else:
            # Backwards-compatible guard when resuming a legacy state.json without stream_receipts:
            # catch punched/unwritten sparse holes (st_blocks == 0 on POSIX).
            try:
                st_stat = p.stat()
                blocks = getattr(st_stat, "st_blocks", None)
                if blocks is not None and int(blocks) == 0:
                    raise SystemExit(
                        f"resuming {ctx_desc}: stream {p} has 0 allocated blocks (empty/punched sparse file); "
                        f"convert again in a new work directory"
                    )
            except OSError as exc:
                raise SystemExit(f"resuming {ctx_desc}: cannot stat stream {p}: {exc}") from exc

    if sidecar_store is not None and req_names:
        sidecar_store.verify_live_sidecars(state, step, req_names, ctx_desc=ctx_desc)
