# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Host hidden-state streams, disk-floor checks, atomic claims, worker registry, and part persistence."""
from __future__ import annotations

import contextlib
import json
import math
import os
import platform
import shutil
import time
import uuid
from enum import Enum
from pathlib import Path

import torch

from fitq.convert.runtime import atomic as _atomic
from fitq.convert.runtime.atomic import host_tag, sanitize_host, tmp_tag


# ----------------------------------------------------------------------------------------------------------------------
# host storage of the streams
# ----------------------------------------------------------------------------------------------------------------------
def file_tensor(path: Path, shape, dtype) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= int(s)
    nbytes = n * torch.empty((), dtype=dtype).element_size()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size != nbytes:
        with open(path, "wb") as f:
            f.truncate(nbytes)
    return torch.from_file(str(path), shared=True, size=n, dtype=dtype).view(*shape)


class Stream:
    """Hidden states [N, S, D] of one token set, ping-pong files (parity) in the work directory. The capture reads and
    writes them through fitq.convert.runtime.streamio (threads, large reads and writes); the rest reads the memory-mapped h[p].
    root: one directory for both parities, or {0: DIR0, 1: DIR1} (--stream-dirs). created[p]: the file of parity p
    was made (or resized) by this process, i.e. it held no earlier layer's rows."""

    def __init__(self, root, name: str, ids: torch.Tensor, D: int, dtype, *, valid_mask: torch.Tensor | None = None):
        self.roots = {p: Path(root[p] if isinstance(root, dict) else root) for p in (0, 1)}
        self.name, self.ids = name, ids
        self.valid_mask = valid_mask
        shape = [ids.shape[0], ids.shape[1], D]
        self.nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        self.created = {p: not self.path(p).exists() or self.path(p).stat().st_size != self.nbytes for p in (0, 1)}
        self.h = {p: file_tensor(self.path(p), shape, dtype) for p in (0, 1)}

    def path(self, p: int) -> Path:
        return self.roots[p] / f"{self.name}.h{p}.bin"

    @property
    def N(self):
        return self.ids.shape[0]


PLACEMENT = "placement.json"   # <transient>/streams/placement.json: the run's stream directories (--stream-dirs)


def stream_roots(spec: str | None, tdir: Path) -> dict:
    """--stream-dirs DIR0,DIR1 -> {0: DIR0, 1: DIR1} (absolute); None -> <transient>/streams for both"""
    if spec is None:
        return {0: Path(tdir) / "streams", 1: Path(tdir) / "streams"}
    parts = [s for s in spec.split(",")]
    if len(parts) != 2 or not all(parts):
        raise SystemExit(f"--stream-dirs {spec!r}: two directories DIR0,DIR1 (parity 0, parity 1)")
    return {p: Path(d).resolve() for p, d in enumerate(parts)}


def check_placement(tdir: Path, roots: dict) -> None:
    """The run's stream placement, recorded at its first start (<transient>/streams/placement.json, tmp + rename): a
    later process (resumed lead, --worker) with other directories is refused (it would read empty files as the
    previous layer's rows)."""
    want = {f"h{p}": str(Path(roots[p]).resolve()) for p in (0, 1)}
    rec = Path(tdir) / "streams" / PLACEMENT
    if rec.exists():
        have = json.loads(rec.read_text())
        if have != want:
            raise SystemExit(f"--stream-dirs: this run's stream files are placed {have} ({rec}), this process asks "
                             f"for {want}: give the run's own directories (a resumed run's streams stay where they are)")
        return
    rec.parent.mkdir(parents=True, exist_ok=True)
    tmp = rec.with_name(f"{PLACEMENT}.{tmp_tag()}.tmp")
    tmp.write_text(json.dumps(want))
    os.replace(tmp, rec)


def parse_floor(s: str) -> tuple:
    """--disk-floor DIR=GB -> (DIR, GB)"""
    d, sep, gb = s.rpartition("=")
    try:
        v = float(gb)
    except ValueError:
        v = -1.0
    if not sep or not d or not (0 <= v < float("inf")):
        raise SystemExit(f"--disk-floor {s!r}: DIR=GB with GB >= 0 (e.g. /var/tmp/run=100)")
    return Path(d), v


def unallocated(p: Path, nbytes: int) -> int:
    """bytes of a (sparse) file of final size nbytes not yet allocated on its drive"""
    try:
        return max(0, nbytes - p.stat().st_blocks * 512)
    except FileNotFoundError:
        return nbytes


def floor_shortfalls(floors: list, todo: list) -> list:
    """--disk-floor: the floors not met. floors [(DIR, GB)]; todo [(PATH, bytes still to be written there)]. Per drive
    (the st_dev of each DIR): free < the largest floor on it + every todo byte whose PATH is on it. -> messages"""
    drives = {}
    for d, gb in floors:
        d.mkdir(parents=True, exist_ok=True)
        e = drives.setdefault(os.stat(d).st_dev, [d, 0.0, 0])
        e[1] = max(e[1], gb)
    for p, n in todo:
        q = Path(p)
        while not q.exists():
            q = q.parent
        e = drives.get(os.stat(q).st_dev)
        if e is not None:
            e[2] += n
    out = []
    for d, gb, n in drives.values():
        free = shutil.disk_usage(d).free
        if free < gb * 1e9 + n:
            out.append(f"{d}: {free / 1e9:.1f} GB free < floor {gb:g} GB + {n / 1e9:.1f} GB the run still writes there")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# card workers (--expert-workers lead, --worker processes): claims, the dense task, the pipelined lead's window
# ----------------------------------------------------------------------------------------------------------------------
def proc_start(pid: int) -> str | None:
    """the process's start time (Linux /proc/<pid>/stat field 22, clock ticks since boot): with the pid it names one
    process (a reused pid has another start time); None where /proc is not there"""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def pid_alive(pid: int) -> bool:
    """the process runs on this host: it exists and is not a zombie (an exited child its parent has not reaped yet:
    it holds no card and writes nothing; capshard_proof found a dead worker's claim kept 'busy' by its zombie)"""
    try:
        if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
            return False
    except (OSError, IndexError):
        pass
    try:
        os.kill(pid, 0)                                  # existence check only, no signal sent
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def multi_host_enabled() -> bool:
    """True when multi-host execution is explicitly opted in via ``FITQ_MULTI_HOST=1|on|true|yes``.

    Keeping this opt-in leaves single-host ``/dev/shm`` placement, striped reductions, local-only
    worker liveness, and local CPU rank sizing 100% untouched when ``FITQ_MULTI_HOST`` is unset.
    Multi-host deployments should keep host clocks synchronized via NTP/chrony so remote worker
    heartbeat/claim TTL checks remain accurate across nodes (lock and spill staleness also anchor
    to shared-FS mtime probes).
    """
    return _atomic.multi_host_enabled()


def remote_worker_ttl_min() -> float:
    """Heartbeat/claim expiry window (minutes) for remote-host workers (``FITQ_REMOTE_WORKER_TTL_MIN``, default 15)."""
    raw = os.environ.get("FITQ_REMOTE_WORKER_TTL_MIN", "15").strip()
    try:
        v = float(raw)
    except ValueError:
        return 15.0
    return max(0.5, v)


def _find_workers_dir(p: Path, work: Path | None = None) -> Path | None:
    if work is not None:
        d = Path(work) / WORKERS_DIR
        return d if d.is_dir() else None
    cur = Path(p).parent
    for _ in range(5):
        cand = cur / WORKERS_DIR
        if cand.is_dir():
            return cand
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def _remote_heartbeat_file(wdir: Path | None, host: str, pid: int) -> Path | None:
    if wdir is None:
        return None
    for name in (f"{sanitize_host(host)}.{pid}.json", f"{host}.{pid}.json"):
        cand = wdir / name
        if cand.is_file():
            return cand
    return None


def _remote_heartbeat_entry(wdir: Path | None, host: str, pid: int) -> dict | None:
    cand = _remote_heartbeat_file(wdir, host, pid)
    if cand is None:
        return None
    try:
        return json.loads(cand.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _remote_heartbeat_fresh(
    wdir: Path | None,
    host: str,
    pid: int,
    ttl_sec: float,
    *,
    now: float | None = None,
) -> bool:
    """True when remote worker ``(host, pid)`` has a heartbeat entry fresher than ``ttl_sec``."""
    if wdir is None or ttl_sec <= 0.0:
        return False
    for name in (f"{sanitize_host(host)}.{pid}.json", f"{host}.{pid}.json"):
        cand = wdir / name
        if not cand.is_file():
            continue
        try:
            hb = json.loads(cand.read_text())
            hb_mtime = float(cand.stat().st_mtime)
        except (OSError, json.JSONDecodeError):
            continue
        hb_last = max(float(hb.get("t_start", 0.0)), float(hb.get("t_active", 0.0)))
        if now is not None:
            return (float(now) - hb_last) < ttl_sec
        age_t = time.time() - hb_last
        if 0.0 <= age_t < ttl_sec:
            return True
        fs_now = _fs_now(wdir)
        ref_now = fs_now if fs_now is not None else time.time()
        return (ref_now - hb_mtime) < ttl_sec
    return False


def claim_owner(
    p: Path,
    *,
    work: Path | None = None,
    remote_ttl_min: float | None = None,
    now: float | None = None,
) -> str:
    """'me' / 'busy' / 'stale' of a claim file {host, pid, start[, ts]}.

    On the same host: stale = process gone, zombie, or PID reused (start time differs).
    On another host (when ``FITQ_MULTI_HOST=1``): uses that worker's heartbeat entry in
    ``<work>/workers/<host>.<pid>.json`` (or claim timestamp/mtime fallback) with ``remote_ttl_min``
    so crashed remote workers expire cleanly while active remote workers stay ``'busy'``.
    """
    try:
        d = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return "busy"                                   # written by a claimer of a tree before atomic claims
    host = d.get("host")
    if host != platform.node():
        if not multi_host_enabled():
            return "busy"
        ttl_sec = 60.0 * (remote_worker_ttl_min() if remote_ttl_min is None else float(remote_ttl_min))
        if ttl_sec <= 0.0:
            return "busy"
        t_now = time.time() if now is None else float(now)
        try:
            pid = int(d["pid"])
        except (KeyError, ValueError, TypeError):
            return "busy"
        wdir = _find_workers_dir(p, work=work)
        hb_p = _remote_heartbeat_file(wdir, str(host or ""), pid)
        if hb_p is not None:
            try:
                hb = json.loads(hb_p.read_text())
                hb_mtime = float(hb_p.stat().st_mtime)
            except (OSError, json.JSONDecodeError):
                hb = None
            if hb is not None:
                c_start, h_start = d.get("start"), hb.get("start")
                if c_start is not None and h_start is not None and str(c_start) != str(h_start):
                    return "stale"
                last_t = max(float(hb.get("t_start", 0.0)), float(hb.get("t_active", 0.0)))
                if now is not None:
                    return "busy" if (t_now - last_t) < ttl_sec else "stale"
                age = t_now - last_t
                if 0.0 <= age < ttl_sec:
                    return "busy"
                fs_now = _fs_now(wdir)
                return "busy" if ((fs_now if fs_now is not None else t_now) - hb_mtime) < ttl_sec else "stale"
        ts = d.get("ts")
        try:
            p_mtime = float(p.stat().st_mtime)
        except OSError:
            return "busy"
        if ts is None:
            ts = p_mtime
        if now is not None:
            return "busy" if (t_now - float(ts)) < ttl_sec else "stale"
        age = t_now - float(ts)
        if 0.0 <= age < ttl_sec:
            return "busy"
        fs_now = _fs_now(p.parent)
        return "busy" if ((fs_now if fs_now is not None else t_now) - p_mtime) < ttl_sec else "stale"
    pid, start = int(d["pid"]), d.get("start")
    now_st = proc_start(pid)
    if start is not None and now_st is not None and now_st != start:
        return "stale"                                  # the pid was reused: the claimer is gone
    if pid == os.getpid():
        return "me"
    return "busy" if pid_alive(pid) else "stale"


class RunRole(str, Enum):
    """Explicit execution role of a converter process (resolved once at startup)."""
    LEAD_CONVERT = "lead_convert"
    LEAD_RECORD = "lead_record"
    LEAD_ROUND_FROM = "lead_round_from"
    LEAD_DENSE_ONLY = "lead_dense_only"
    WORKER = "worker"


class RunPhase(str, Enum):
    """Single-source-of-truth lifecycle phase persisted in state.json for lead resume & worker exit."""
    HOUT = "hout"
    TRUNK = "trunk"
    DRAIN_PENDING = "drain_pending"
    MTP = "mtp"
    TABLES = "tables"
    HEAD = "head"
    WRITE = "write"
    DONE = "done"
    RECORDED = "recorded"
    DENSE_CHECKED = "dense_checked"


class LayerStatus(str, Enum):
    """Per-layer lifecycle status tracked in state['layers']."""
    UNCAPTURED = "uncaptured"
    LOOP_PARTIAL = "loop_partial"
    CAPTURED_PENDING = "captured_pending"
    ASSEMBLED = "assembled"


WORKER_EXIT_PHASES = frozenset({
    RunPhase.WRITE.value,
    RunPhase.DONE.value,
    RunPhase.RECORDED.value,
    RunPhase.DENSE_CHECKED.value,
})


def resolve_run_role(a) -> RunRole:
    """Resolve the converter's single explicit RunRole from parsed CLI args."""
    if getattr(a, "worker", False):
        return RunRole.WORKER
    if getattr(a, "record_to", None):
        return RunRole.LEAD_RECORD
    if getattr(a, "round_from", None):
        return RunRole.LEAD_ROUND_FROM
    if getattr(a, "dense_only", False):
        return RunRole.LEAD_DENSE_ONLY
    return RunRole.LEAD_CONVERT


class TaskStatus(str, Enum):
    OPEN = "open"
    CLAIMED_SELF = "claimed_self"
    CLAIMED_OTHER = "claimed_other"
    STALE = "stale"
    DONE = "done"


def task_status(claim_path: Path, done_paths) -> TaskStatus:
    """Unified state of a distributed task backed by `claim_path` and one or more completion files `done_paths`."""
    paths = [done_paths] if isinstance(done_paths, (str, Path)) else list(done_paths)
    if paths and all(Path(dp).exists() for dp in paths):
        return TaskStatus.DONE
    cp = Path(claim_path)
    if not cp.exists():
        return TaskStatus.OPEN
    owner = claim_owner(cp)
    if owner == "me":
        return TaskStatus.CLAIMED_SELF
    if owner == "stale":
        return TaskStatus.STALE
    return TaskStatus.CLAIMED_OTHER


def is_claimable(claim_path: Path, done_paths) -> bool:
    """True when this process may claim or resume the task (OPEN, CLAIMED_SELF, or STALE)."""
    return task_status(claim_path, done_paths) in (TaskStatus.OPEN, TaskStatus.CLAIMED_SELF, TaskStatus.STALE)


_FS_NOW_CACHE: dict[str, tuple[float, float]] = {}
_FS_NOW_MIN_INTERVAL_S = 1.0


def _fs_now(directory: Path, *, min_interval_s: float = _FS_NOW_MIN_INTERVAL_S) -> float | None:
    """Return the shared filesystem server's current mtime clock via a rate-limited short-lived probe file."""
    d = Path(directory)
    key = str(d)
    mono = time.monotonic()
    if min_interval_s > 0.0:
        cached = _FS_NOW_CACHE.get(key)
        if cached is not None:
            dt = mono - cached[0]
            if 0.0 <= dt < min_interval_s:
                return cached[1] + dt
    probe = d / f".clock_probe.{tmp_tag()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        fd = os.open(str(probe), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            st = os.fstat(fd)
        finally:
            os.close(fd)
        val = float(st.st_mtime)
        _FS_NOW_CACHE[key] = (mono, val)
        return val
    except OSError:
        return None
    finally:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass


def _read_lock_identity(lock_path: Path) -> tuple[int, int, dict, float] | None:
    try:
        st = os.lstat(lock_path)
        raw = lock_path.read_text()
    except OSError:
        return None
    try:
        info = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        info = {}
    return st.st_dev, st.st_ino, info, st.st_mtime


def _snapshot_stale(
    snap: tuple[int, int, dict, float],
    stale_sec: float,
    *,
    lock_dir: Path | None = None,
) -> bool:
    _, _, info, mtime = snap
    same_host = info.get("host") == platform.node()
    if same_host:
        try:
            pid = int(info["pid"])
        except (KeyError, ValueError, TypeError):
            pid = None
        if pid is not None:
            st = proc_start(pid)
            if info.get("start") is not None and st is not None and st != info.get("start"):
                return True
            if not pid_alive(pid):
                return True
            return False
    now = time.time()
    ts = info.get("ts")
    age_m = now - mtime
    age_t = (now - float(ts)) if ts is not None else age_m
    if not same_host and lock_dir is not None and (age_m > stale_sec or age_t > stale_sec or age_m < 0.0):
        fs_now = _fs_now(lock_dir)
        if fs_now is not None:
            return (fs_now - mtime) > stale_sec
    return min(age_m, age_t) > stale_sec


def _lock_holder_stale(lock_path: Path, stale_sec: float) -> bool:
    snap = _read_lock_identity(lock_path)
    return False if snap is None else _snapshot_stale(snap, stale_sec, lock_dir=lock_path.parent)


def _create_lock_file(lp: Path, payload: bytes, token: str) -> tuple[int, int] | None:
    tmp = lp.with_name(f"{lp.name}.{tmp_tag()}.{token[:8]}.tmp")
    try:
        fd = os.open(str(tmp), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
        try:
            os.link(tmp, lp)
        except FileExistsError:
            return None
        except OSError as exc:
            if exc.errno not in _atomic.NO_HARDLINK_ERRNOS:
                raise
        else:
            st = os.lstat(lp)
            return st.st_dev, st.st_ino
    finally:
        tmp.unlink(missing_ok=True)
    try:
        fd = os.open(str(lp), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            os.write(fd, payload)
            st = os.fstat(fd)
        finally:
            os.close(fd)
        return st.st_dev, st.st_ino
    except FileExistsError:
        return None


def _unlink_if_owned(lp: Path, dev: int, ino: int, token: str) -> bool:
    cur = _read_lock_identity(lp)
    if cur is None or (cur[0], cur[1]) != (dev, ino) or cur[2].get("token") != token:
        return False
    try:
        lp.unlink()
        return True
    except OSError:
        return False


def _try_acquire_reclaim(reclaim_p: Path, stale_sec: float) -> tuple[int, int, str] | None:
    rtok = uuid.uuid4().hex
    rpayload = json.dumps({
        "host": platform.node(),
        "pid": os.getpid(),
        "start": proc_start(os.getpid()),
        "ts": time.time(),
        "token": rtok,
    }).encode("utf-8")
    res = _create_lock_file(reclaim_p, rpayload, rtok)
    if res is not None:
        return res[0], res[1], rtok
    rsnap = _read_lock_identity(reclaim_p)
    if rsnap is not None and _snapshot_stale(rsnap, max(5.0, min(stale_sec, 30.0)), lock_dir=reclaim_p.parent):
        retired = reclaim_p.with_name(f"{reclaim_p.name}.retired.{host_tag()}.{os.getpid()}.{rtok[:8]}")
        try:
            os.rename(reclaim_p, retired)
            retired.unlink(missing_ok=True)
        except OSError:
            pass
    return None


@contextlib.contextmanager
def exclusive_file_lock(lock_path: Path, *, stale_sec: float = 60.0):
    """Cross-host atomic file lock (``os.link`` / ``O_CREAT | O_EXCL``) safe over POSIX, NFS, and SSHFS/FUSE.

    Uses a per-acquisition unique token + inode check and serialized stale recovery so neither
    concurrent stale-lock reclaimers nor a slow holder's ``finally`` can unlink a live replacement lock.
    Raises ``FileNotFoundError`` if ``lock_path.parent`` does not exist or vanishes.
    """
    lp = Path(lock_path)
    d = lp.parent
    reclaim_p = lp.with_name(f"{lp.name}.reclaim")
    token = uuid.uuid4().hex
    owner_id: tuple[int, int] | None = None
    acquire_ts = 0.0
    poll_s = 0.005
    max_poll_s = 0.05
    while owner_id is None:
        if not d.is_dir():
            raise FileNotFoundError(str(d))
        acquire_ts = time.time()
        payload = json.dumps({
            "host": platform.node(),
            "pid": os.getpid(),
            "start": proc_start(os.getpid()),
            "ts": acquire_ts,
            "token": token,
        }).encode("utf-8")
        owner_id = _create_lock_file(lp, payload, token)
        if owner_id is not None:
            break
        snap = _read_lock_identity(lp)
        if snap is not None and _snapshot_stale(snap, stale_sec, lock_dir=d):
            rguard = _try_acquire_reclaim(reclaim_p, stale_sec)
            if rguard is not None:
                try:
                    cur = _read_lock_identity(lp)
                    if (
                        cur is not None
                        and (cur[0], cur[1]) == (snap[0], snap[1])
                        and cur[2].get("token") == snap[2].get("token")
                        and _snapshot_stale(cur, stale_sec, lock_dir=d)
                    ):
                        retired = lp.with_name(f"{lp.name}.retired.{host_tag()}.{os.getpid()}.{token[:8]}")
                        try:
                            os.rename(lp, retired)
                            retired.unlink(missing_ok=True)
                        except OSError:
                            pass
                        acquire_ts = time.time()
                        payload = json.dumps({
                            "host": platform.node(),
                            "pid": os.getpid(),
                            "start": proc_start(os.getpid()),
                            "ts": acquire_ts,
                            "token": token,
                        }).encode("utf-8")
                        owner_id = _create_lock_file(lp, payload, token)
                finally:
                    _unlink_if_owned(reclaim_p, rguard[0], rguard[1], rguard[2])
                if owner_id is not None:
                    break
                continue
        time.sleep(poll_s)
        poll_s = min(max_poll_s, poll_s * 1.5)
    my_dev, my_ino = owner_id
    try:
        yield
    finally:
        slow_or_contended = (time.time() - acquire_ts) >= (stale_sec * 0.5) or reclaim_p.exists()
        if slow_or_contended:
            rguard = None
            deadline = time.time() + 2.0
            rpoll_s = 0.002
            while rguard is None and time.time() < deadline:
                rguard = _try_acquire_reclaim(reclaim_p, stale_sec)
                if rguard is None:
                    time.sleep(rpoll_s)
                    rpoll_s = min(0.02, rpoll_s * 1.5)
            if rguard is not None:
                try:
                    _unlink_if_owned(lp, my_dev, my_ino, token)
                finally:
                    _unlink_if_owned(reclaim_p, rguard[0], rguard[1], rguard[2])
        else:
            _unlink_if_owned(lp, my_dev, my_ino, token)


@contextlib.contextmanager
def file_lock(lock_path: Path, *, stale_sec: float = 60.0):
    """Exclusive file lock: kernel ``fcntl.flock`` on single-host, cross-host ``exclusive_file_lock`` under ``FITQ_MULTI_HOST=1``."""
    lp = Path(lock_path)
    if multi_host_enabled():
        excl = lp.with_suffix(".excl") if lp.suffix == ".lock" else lp.with_name(f"{lp.name}.excl")
        with exclusive_file_lock(excl, stale_sec=stale_sec):
            yield
        return
    if not lp.parent.is_dir():
        raise FileNotFoundError(str(lp.parent))
    if os.name != "posix":
        yield
        return
    import fcntl

    with open(lp, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


@contextlib.contextmanager
def claims_lock(directory: Path, *, stale_sec: float = 60.0):
    """Exclusive directory lock for claim check/takeover/release (``fcntl.flock`` on single-host, cross-host when ``FITQ_MULTI_HOST=1``)."""
    with file_lock(Path(directory) / ".claims.lock", stale_sec=stale_sec):
        yield


def claim_file(p: Path) -> bool:
    """Claims a task: True when this process holds p (new, held already, or a stale claim taken over), False while
    another live process holds it or if the task directory was removed concurrently by completed-layer cleanup. Check
    and takeover run under a cross-host atomic lock (<dir>/.claims.excl) so two processes across one or multiple hosts
    cannot take over a stale claim concurrently. The claim is written atomically (tmp + rename)."""
    try:
        with claims_lock(p.parent):
            if not p.parent.is_dir():
                return False
            if p.exists():
                o = claim_owner(p)
                if o == "me":
                    return True
                if o == "busy":
                    return False
            tmp = p.with_name(f"{p.name}.{tmp_tag()}.tmp")
            tmp.write_text(json.dumps({
                "host": platform.node(),
                "pid": os.getpid(),
                "start": proc_start(os.getpid()),
                "ts": time.time(),
            }))
            os.replace(tmp, p)
            return True
    except FileNotFoundError:
        return False


WORKERS_DIR = "workers"   # <work>/workers/<host>.<pid>.json: the run's --worker processes (the pipelined lead's rule)


_PCIE_ROOT_CACHE: str | None = None


def parse_pcie_root_from_sysfs(real_path: str) -> str:
    """Extract the upstream PCIe root-bus/root-port identifier from a resolved ``/sys/devices/pci...`` path."""
    parts = [p for p in str(real_path).split("/") if p]
    for i, seg in enumerate(parts):
        if seg.startswith("pci") and ":" in seg:
            if i + 2 < len(parts):
                return f"{seg}/{parts[i + 1]}"
            return seg
    return ""


def gpu_pcie_root_group(dev: int = 0) -> str:
    """Return this process's CUDA GPU upstream PCIe root port (e.g. ``'pci0000:00/0000:00:02.0'``), or ``''``."""
    global _PCIE_ROOT_CACHE
    if dev == 0 and _PCIE_ROOT_CACHE is not None:
        return _PCIE_ROOT_CACHE
    root = ""
    try:
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(int(dev))
            dom = int(getattr(p, "pci_domain_id", 0))
            bus = int(getattr(p, "pci_bus_id", -1))
            slot = int(getattr(p, "pci_device_id", -1))
            if bus >= 0 and slot >= 0:
                sysfs = Path(f"/sys/bus/pci/devices/{dom:04x}:{bus:02x}:{slot:02x}.0")
                if sysfs.exists():
                    root = parse_pcie_root_from_sysfs(os.path.realpath(sysfs))
    except Exception:
        root = ""
    if dev == 0:
        _PCIE_ROOT_CACHE = root
    return root


def worker_beat(work: Path, t_start: float) -> None:
    """A --worker's registry entry {host, pid, start, t_start, t_active, pcie_root}: written atomically."""
    d = Path(work) / WORKERS_DIR
    d.mkdir(parents=True, exist_ok=True)
    name_tag = f"{host_tag()}.{os.getpid()}" if multi_host_enabled() else f"{platform.node()}.{os.getpid()}"
    p = d / f"{name_tag}.json"
    tmp = p.with_name(f"{p.name}.tmp")
    rec = {
        "host": platform.node(),
        "pid": os.getpid(),
        "start": proc_start(os.getpid()),
        "t_start": t_start,
        "t_active": time.time(),
    }
    pcie_root = gpu_pcie_root_group()
    if pcie_root:
        rec["pcie_root"] = pcie_root
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, p)


def live_workers(work: Path, minutes: float, now: float | None = None, *, local_only: bool = False) -> list:
    """The registry entries of the run's live ``--worker`` processes active within the last ``minutes`` minutes.

    Same-host entries verify local PID liveness and start time; remote-host entries (when ``local_only=False`` and
    ``FITQ_MULTI_HOST=1``) rely on recent ``t_start``/``t_active`` heartbeats.
    """
    explicit_now = now is not None
    d, now, out = Path(work) / WORKERS_DIR, time.time() if now is None else now, []
    allow_remote = (not local_only) and multi_host_enabled()
    for p in sorted(d.glob("*.json")) if d.exists() else ():
        try:
            e = json.loads(p.read_text())
            pid = int(e["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        same_host = e.get("host") == platform.node()
        if same_host:
            if not pid_alive(pid):
                continue
            st = proc_start(pid)
            if e.get("start") is not None and st is not None and st != e["start"]:
                continue   # the pid names another process now
        elif not allow_remote:
            continue
        last_t = max(float(e.get("t_start", 0)), float(e.get("t_active", 0)))
        if explicit_now:
            fresh = (now - last_t) < minutes * 60
        elif same_host:
            fresh = (now - last_t) < minutes * 60
        else:
            age = now - last_t
            if 0.0 <= age < minutes * 60:
                fresh = True
            else:
                try:
                    mt = float(p.stat().st_mtime)
                except OSError:
                    continue
                fs_now = _fs_now(d)
                fresh = ((fs_now if fs_now is not None else now) - mt) < minutes * 60
        if fresh:
            out.append(e)
    return out


def registered_since(work: Path, t0: float, *, local_only: bool = False) -> bool:
    """A ``--worker`` (local, or any host when ``FITQ_MULTI_HOST=1``) registered at or after ``t0``."""
    d = Path(work) / WORKERS_DIR
    allow_remote = (not local_only) and multi_host_enabled()
    for p in sorted(d.glob("*.json")) if d.exists() else ():
        try:
            e = json.loads(p.read_text())
            if (e.get("host") == platform.node() or allow_remote) and float(e["t_start"]) >= t0:
                return True
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return False


def lead_may_claim(work: Path, minutes: float, t0: float | None = None, grace: float = 0.0,
                   now: float | None = None, since: float | None = None) -> bool:
    """--pipeline lead: it takes a dense task or an expert chunk itself only when no live card worker started, claimed
    or saved work, or polled for work (an idle worker beats once a minute) within `minutes` (or none is alive): a live
    worker takes open work within its next poll. Grace (--lead-claim-grace-min): while no worker has registered since
    the lead's start t0 (e.g. a restart or a run script that launches workers once the first calls exist), the lead
    waits `grace` minutes counted from `since` (when it first found open work; default t0). A worker that registered
    and later exited leaves open work to the lead. minutes <= 0 allows the lead to claim immediately."""
    if minutes <= 0:
        return True
    live_now = now
    now = time.time() if now is None else now
    if live_workers(work, minutes, live_now):
        return False
    if t0 is None or grace <= 0 or registered_since(work, t0):
        return True
    return now - (t0 if since is None else since) >= grace * 60


def same_obj(x, y) -> bool:
    """content equality of two saved parts (tensors bit for bit with dtype and shape; dicts, lists, tuples, records
    by their fields): torch.save's bytes differ between two saves of the same object (its serialization id)"""
    if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
        return (isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor) and x.dtype == y.dtype
                and x.shape == y.shape and torch.equal(x, y))
    if type(x) is not type(y):
        return False
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(same_obj(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(same_obj(u, v) for u, v in zip(x, y))
    if hasattr(x, "__dict__") and not isinstance(x, type):
        return same_obj(vars(x), vars(y))
    return bool(x == y) if not (isinstance(x, float) and x != x) else y != y


def spill_dir_reclaimable(
    p: Path,
    alive,
    *,
    now: float | None = None,
    work: Path | None = None,
) -> bool:
    """True when an unreferenced spill dir (``<name>.spill.[<host>.]<pid>.<ns>``) has a dead or expired writer."""
    _, sep, tail = p.name.partition(".spill.")
    if not sep or not tail:
        return False
    tail_parts = tail.split(".")
    host: str | None = None
    pid: int | None = None
    if len(tail_parts) >= 3:
        host = tail_parts[0]
        try:
            pid = int(tail_parts[1])
        except ValueError:
            pid = None
    else:
        try:
            pid = int(tail_parts[0])
        except (IndexError, ValueError):
            pid = None
    if host is not None and host != host_tag():
        if not multi_host_enabled():
            return False
        ttl_sec = 60.0 * remote_worker_ttl_min()
        wdir = _find_workers_dir(p, work=work)
        if pid is not None and _remote_heartbeat_fresh(wdir, host, pid, ttl_sec, now=now):
            return False
        try:
            latest_mtime = float(p.stat().st_mtime)
            if p.is_dir():
                with os.scandir(p) as it:
                    for entry in it:
                        try:
                            mt = float(entry.stat(follow_symlinks=False).st_mtime)
                            if mt > latest_mtime:
                                latest_mtime = mt
                        except OSError:
                            pass
        except OSError:
            return False
        if now is not None:
            return (float(now) - latest_mtime) >= ttl_sec
        age = time.time() - latest_mtime
        if 0.0 <= age < ttl_sec:
            return False
        fs_now = _fs_now(p.parent)
        return ((fs_now if fs_now is not None else time.time()) - latest_mtime) >= ttl_sec
    return pid is None or pid == os.getpid() or not alive(pid)


def save_part(path: Path, obj) -> str:
    """A part saved by one of possibly several processes: written to a tmp name of this process, then linked in only
    if the part does not exist yet (os.link: create-if-absent, atomic), so a part once there is never replaced while
    the lead may be reading it. On filesystems without hardlink support (exFAT, some FUSE mounts) the publish falls
    back to an atomic os.replace guarded by the same exists-check. 'saved' | 'same' (another process saved it first,
    same content: this copy dropped) | 'conflict' (saved first with DIFFERENT content: the first one stays;
    <path>.conflict.json records it)."""
    tmp = path.with_name(f"{path.name}.{tmp_tag()}.tmp")
    try:
        torch.save(obj, tmp)
        try:
            _atomic.publish_new(tmp, path)
        except FileExistsError:
            tmp.unlink(missing_ok=True)
            if same_obj(obj, torch.load(path, map_location="cpu", weights_only=False)):
                return "same"
            rec = path.with_name(path.name + ".conflict.json")
            rec.write_text(json.dumps({"kept": "the first copy linked in", "dropped_by":
                                       {"host": platform.node(), "pid": os.getpid()}}))
            return "conflict"
        tmp.unlink(missing_ok=True)
        _atomic.evict_page_cache(path, sync=True)
        return "saved"
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_dense_task(p: Path, hres: dict) -> None:
    """--pipeline: a captured layer's dense task (<transient>/capture/L###.dense.pt), packing bit-exact symmetric
    2D H_in matrices as upper triangles (2x smaller & faster) and written atomically next to its expert calls."""
    from fitq.convert.hout import pack_sym_triu

    h_raw = hres.get("H") or {}
    h_triu, h_dim, h_full = {}, {}, {}
    for k, H in h_raw.items():
        H_cpu = H.detach().cpu() if isinstance(H, torch.Tensor) else H
        if (isinstance(H_cpu, torch.Tensor) and H_cpu.dim() == 2 and H_cpu.shape[0] == H_cpu.shape[1]
                and torch.equal(H_cpu, H_cpu.T)):
            h_triu[k] = pack_sym_triu(H_cpu)
            h_dim[k] = int(H_cpu.shape[0])
        else:
            h_full[k] = H_cpu
    payload = {k: v for k, v in hres.items() if k != "H"}
    payload["H"] = h_full
    if h_triu:
        payload["H_triu"] = h_triu
        payload["H_dim"] = h_dim
    tmp = p.with_name(f"{p.name}.{tmp_tag()}.tmp")
    try:
        torch.save({"hres": payload}, tmp)
        os.replace(tmp, p)
        from fitq.convert.runtime.atomic import evict_page_cache
        evict_page_cache(p, sync=True)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_dense_task(p: Path) -> dict | None:
    """The hres of a dense task; None when the file is gone (the layer was assembled, or the task was never written)."""
    from fitq.convert.hout import unpack_sym_triu

    try:
        hres = torch.load(p, weights_only=False)["hres"]
    except FileNotFoundError:
        return None
    if "H_triu" in hres:
        H_map = dict(hres.get("H") or {})
        dims = hres.get("H_dim") or {}
        for k, triu in hres["H_triu"].items():
            H_map[k] = unpack_sym_triu(triu, int(dims[k]))
        hres = {k: v for k, v in hres.items() if k not in ("H_triu", "H_dim")}
        hres["H"] = H_map
    return hres


RECORDING = "recording.json"   # --record-to: {format, inputs, converter, layers: {L###: {coverage, calls, ...}}}


def recording_manifest(d: Path) -> dict | None:
    """A recording's manifest (--record-to / --round-from), None when there is none."""
    try:
        return json.loads((Path(d) / RECORDING).read_text())
    except FileNotFoundError:
        return None


def record_layer(d: Path, inputs: dict, converter: dict, name: str, entry: dict) -> None:
    """Adds one recorded layer to the recording's manifest (written atomically after its files): a recording made from
    other inputs is refused, an existing entry of the layer replaced (a re-recording)."""
    man = recording_manifest(d) or {"format": "fitq.recording/1", "inputs": inputs, "converter": converter,
                                    "layers": {}}
    if man["inputs"] != inputs:
        raise SystemExit(f"--record-to {d}: holds a recording of other inputs; record into a new directory")
    man["layers"][name] = entry
    tmp = Path(d) / f"{RECORDING}.{tmp_tag()}.tmp"
    tmp.write_text(json.dumps(man, indent=1, sort_keys=True))
    os.replace(tmp, Path(d) / RECORDING)


def restore_layer_stats(state: dict, layers: Path, todo, layers_prefix: str, *, mtp_prefix: str | None = None) -> list:
    """Decoder layers (and MTP) assembled after the lead's last state save (a kill or budget exit between the assembly
    and the save): their stats (state['stats'], meta.stats) are put back from <work>/layers/L###.pt['stats'] (or
    MTP.pt['stats']). Only layers with a file and no stats key at all are read. Returns those layer labels."""
    pre = layers_prefix
    have = {int(k[len(pre):].split(".", 1)[0]) for k in state["stats"] if k.startswith(pre)
            and k[len(pre):].split(".", 1)[0].isdigit()}
    got: list = []
    for j in todo:
        p = layers / f"L{j:03d}.pt"
        if j not in have and p.exists():
            state["stats"].update(torch.load(p, weights_only=False)["stats"])
            state.setdefault("layers", {})[str(j)] = LayerStatus.ASSEMBLED.value
            got.append(j)
    mtp_p = layers / "MTP.pt"
    if mtp_prefix and mtp_p.exists():
        has_mtp_stats = any(k.startswith(mtp_prefix) for k in state["stats"])
        if not has_mtp_stats:
            state["stats"].update(torch.load(mtp_p, weights_only=False)["stats"])
            state.setdefault("layers", {})["MTP"] = LayerStatus.ASSEMBLED.value
            got.append("MTP")
    return got


def pipeline_wait(pending: list, K: int, work, assemble, idle) -> None:
    """--pipeline K lead: while >= K captured layers are open (pending = captured, not assembled), assemble any
    completed layer immediately and claim open work on ANY pending layer (oldest first) instead of HOL-blocking on
    `min(pending)` while another worker finishes its last chunk; call `idle()` only when nothing completed and no
    pending layer has open work. K = 1 after the last capture drains all open layers."""
    while pending and len(pending) >= K:
        progressed = False
        for j in sorted(pending):
            if j not in pending:
                continue
            before = len(pending)
            assemble(j)
            if len(pending) < before:
                progressed = True
            if len(pending) < K:
                return
        for j in sorted(pending):
            if j not in pending:
                continue
            if work(j):
                progressed = True
                assemble(j)
                break
            before = len(pending)
            assemble(j)
            if len(pending) < before:
                progressed = True
                if len(pending) < K:
                    return
        if pending and len(pending) >= K and not progressed:
            idle()
