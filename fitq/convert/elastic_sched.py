# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Elastic capture/round GPU role partitioning with automatic bidirectional work-stealing.

On multi-GPU runs (``N >= 4`` GPUs with cross-layer pipelining ``window >= 2``), partitions GPUs
into ``C`` capture-affinity ranks (lead + ``C - 1`` workers) and ``N - C`` rounding-affinity ranks
so capture of layer ``L + 1`` overlaps rounding/packing of layer ``L`` without barrier stampedes
or N-way disk/tmpfs contention, while producing 0-bit identical outputs:

  - Capture-affinity ranks prioritize open capture slices and automatically steal open rounding
    chunks whenever the capture queue is empty or the pipeline window is full.
  - Rounding-affinity ranks stay on open rounding work without yielding to capture while pending
    layers exist, and automatically steal open capture slices whenever the rounding queue empties
    or capture starves the pipeline (``pending_count == 0`` or prolonged capture wait).
  - Controlled via ``FITQ_ELASTIC_SCHED`` (default ``1``; set ``0|off`` to revert to all-N capture)
    and optional ``FITQ_ELASTIC_CAP_GPUS`` override.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import os
from pathlib import Path
import platform
import time
from typing import Callable

from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.runtime.workers import gpu_pcie_root_group, live_workers

ELASTIC_STATE_FILE = "elastic_sched.json"
DEFAULT_STEAL_GRACE_SEC = 2.0
_DISABLED_ENV = frozenset({"0", "off", "false", "no"})


class ElasticRole(str, Enum):
    """Per-process scheduling affinity role (work-stealing allows any role to take any task when idle)."""

    CAPTURE = "capture"
    ROUND = "round"
    SHARED = "shared"


def worker_id(host: str | None, pid: int) -> str:
    """Host-qualified worker identity ``'<host>:<pid>'`` safe against duplicate PIDs across hosts/containers."""
    h = str(host or "").strip() or platform.node()
    return f"{h}:{int(pid)}"


@dataclass(frozen=True)
class ElasticPlan:
    """Snapshot of the active elastic capture/round role partition."""

    enabled: bool
    n_gpus: int
    cap_gpus: int
    round_gpus: int
    reason: str
    capture_pids: tuple[int, ...] = ()
    round_pids: tuple[int, ...] = ()
    capture_ids: tuple[str, ...] = ()
    round_ids: tuple[str, ...] = ()
    pending_count: int = 0
    window: int = 1


def elastic_sched_enabled() -> bool:
    """True unless explicitly disabled via ``FITQ_ELASTIC_SCHED=0|off|false|no``."""
    raw = os.environ.get("FITQ_ELASTIC_SCHED", "1").strip().lower()
    return raw not in _DISABLED_ENV


def _parse_env_cap_gpus() -> int | None:
    raw = os.environ.get("FITQ_ELASTIC_CAP_GPUS", "").strip()
    if not raw:
        return None
    try:
        v = int(raw)
    except ValueError:
        return None
    return v if v >= 1 else None


def compute_capture_pool_size(
    n_gpus: int,
    window: int,
    *,
    cap_sec: float | None = None,
    round_sec: float | None = None,
    env_cap_gpus: int | None = None,
) -> int:
    """Compute capture-affinity GPU count ``C`` for ``n_gpus`` GPUs and pipeline ``window``.

    - When ``n_gpus < 4`` or ``window < 2``: returns ``max(1, n_gpus)`` (no partitioning).
    - When ``cap_sec`` and ``round_sec`` EMAs are positive: allocates GPUs proportionally to
      ``cap_sec / (cap_sec + round_sec)``, clamped to ``[max(1, n_gpus // 4), n_gpus - 1]`` so
      neither stage starves.
    - Cold-start default for ``n_gpus >= 4``: balanced split ``max(2, min(n_gpus - 2, n_gpus // 2))``
      (e.g. ``4 -> 2``, ``6 -> 3``, ``8 -> 4``).
    """
    n = max(1, int(n_gpus))
    if n < 4 or int(window) < 2:
        return n
    override = env_cap_gpus if env_cap_gpus is not None else _parse_env_cap_gpus()
    if override is not None:
        return max(1, min(n, int(override)))
    if cap_sec is not None and round_sec is not None and cap_sec > 0.0 and round_sec > 0.0:
        frac = float(cap_sec) / (float(cap_sec) + float(round_sec))
        want = int(round(n * frac))
        lo = max(1, n // 4)
        hi = n - 1
        return max(lo, min(hi, want))
    return max(2, min(n - 2, n // 2))


def write_elastic_state(work: Path, sig: str, plan: ElasticPlan, *, updated: float | None = None) -> Path:
    """Atomically persist the current elastic role partition into ``<work>/elastic_sched.json``."""
    p = Path(work) / ELASTIC_STATE_FILE
    payload = {
        "sig": str(sig),
        "enabled": bool(plan.enabled),
        "n_gpus": int(plan.n_gpus),
        "cap_gpus": int(plan.cap_gpus),
        "round_gpus": int(plan.round_gpus),
        "reason": str(plan.reason),
        "capture_pids": [int(x) for x in plan.capture_pids],
        "round_pids": [int(x) for x in plan.round_pids],
        "capture_ids": [str(x) for x in plan.capture_ids],
        "round_ids": [str(x) for x in plan.round_ids],
        "pending_count": int(plan.pending_count),
        "window": int(plan.window),
        "updated": float(time.time() if updated is None else updated),
    }
    atomic_write_json(p, payload)
    return p


def read_elastic_state(work: Path, *, sig: str) -> dict | None:
    """Read and validate ``<work>/elastic_sched.json`` (returns None if missing, stale, or mismatched)."""
    p = Path(work) / ELASTIC_STATE_FILE
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("sig") != sig:
        return None
    return data


def resolve_worker_role(state: dict | None, pid: int, *, sig: str, host: str | None = None) -> ElasticRole:
    """Resolve ``ElasticRole`` for ``(host, pid)`` from a published elastic state dict."""
    if not isinstance(state, dict) or state.get("sig") != sig or not state.get("enabled"):
        return ElasticRole.SHARED
    cap_ids = state.get("capture_ids") or ()
    rnd_ids = state.get("round_ids") or ()
    if cap_ids or rnd_ids:
        wid = worker_id(host, pid)
        if wid in cap_ids:
            return ElasticRole.CAPTURE
        if wid in rnd_ids:
            return ElasticRole.ROUND
        return ElasticRole.SHARED
    p_int = int(pid)
    if p_int in (state.get("capture_pids") or ()):
        return ElasticRole.CAPTURE
    if p_int in (state.get("round_pids") or ()):
        return ElasticRole.ROUND
    return ElasticRole.SHARED


def worker_should_prefer_capture(
    role: ElasticRole,
    *,
    has_round_work: bool,
    pending_count: int,
    capture_wait_sec: float = 0.0,
    steal_grace_sec: float = DEFAULT_STEAL_GRACE_SEC,
) -> bool:
    """True when this worker should check/claim capture slices ahead of rounding work.

    - ``CAPTURE`` and ``SHARED`` roles always prioritize capture slices.
    - ``ROUND`` roles stay on open rounding work while ``pending_count >= 1`` and open rounding work
      exists, automatically stealing capture slices whenever the rounding queue empties, the pipeline
      is starved (``pending_count <= 0``), or a single-layer pipeline has waited beyond ``steal_grace_sec``.
    """
    if role != ElasticRole.ROUND:
        return True
    if not has_round_work:
        return True
    if int(pending_count) <= 0:
        return True
    if int(pending_count) <= 1 and float(capture_wait_sec) >= float(steal_grace_sec):
        return True
    return False


def worker_should_yield_for_capture(
    role: ElasticRole,
    *,
    has_open_capture_fn: Callable[[], bool] | None,
    has_more_round_work: bool,
    pending_count: int,
) -> bool:
    """Return whether a worker rounding a layer should yield between chunks for an open capture slice."""
    if has_open_capture_fn is None:
        return False
    if role == ElasticRole.ROUND and has_more_round_work and int(pending_count) >= 1:
        return False
    return bool(has_open_capture_fn())


def select_topology_balanced_workers(
    lead_pid: int,
    lead_root: str,
    worker_entries: list[dict],
    cap_gpus: int,
    *,
    lead_host: str | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[int, ...], tuple[int, ...]]:
    """Partition lead + ``worker_entries`` by host-qualified ``(host:pid)`` balanced across host+PCIe root ports.

    Returns ``(capture_ids, round_ids, capture_pids, round_pids)``. Qualifies ``pcie_root`` by host so
    multi-host nodes sharing identical PCIe bus addresses or container PIDs never collide.
    """
    l_host = str(lead_host or "").strip() or platform.node()
    l_id = worker_id(l_host, lead_pid)
    items: list[tuple[str, int, str, str]] = []
    for e in worker_entries:
        eh = str(e.get("host") or "").strip() or l_host
        ep = int(e["pid"])
        eid = worker_id(eh, ep)
        if eid == l_id:
            continue
        items.append((eid, ep, eh, str(e.get("pcie_root") or "")))

    cap_w = max(0, int(cap_gpus) - 1)
    if cap_w <= 0 or cap_w >= len(items):
        cap_slice = items[:cap_w]
        rnd_slice = items[cap_w:]
        return (
            (l_id, *(it[0] for it in cap_slice)),
            tuple(it[0] for it in rnd_slice),
            (int(lead_pid), *(it[1] for it in cap_slice)),
            tuple(it[1] for it in rnd_slice),
        )

    hosts_present = {l_host} | {it[2] for it in items}
    multi_host = len(hosts_present) > 1

    def _qual_root(h: str, raw_r: str) -> str:
        if raw_r:
            return f"{h}:{raw_r}" if multi_host else raw_r
        return h if multi_host else ""

    l_qroot = _qual_root(l_host, str(lead_root or ""))
    buckets: dict[str, list[tuple[str, int]]] = {}
    for eid, ep, eh, raw_r in items:
        qr = _qual_root(eh, raw_r)
        buckets.setdefault(qr, []).append((eid, ep))
    distinct_roots = {r for r in buckets if r} | ({l_qroot} if l_qroot else set())
    if len(distinct_roots) < 2:
        cap_slice = items[:cap_w]
        rnd_slice = items[cap_w:]
        return (
            (l_id, *(it[0] for it in cap_slice)),
            tuple(it[0] for it in rnd_slice),
            (int(lead_pid), *(it[1] for it in cap_slice)),
            tuple(it[1] for it in rnd_slice),
        )

    counts: dict[str, int] = {r: 0 for r in buckets}
    if l_qroot:
        counts[l_qroot] = counts.get(l_qroot, 0) + 1
    chosen: list[tuple[str, int]] = []
    root_order = list(buckets.keys())
    while len(chosen) < cap_w:
        avail_roots = [r for r in root_order if buckets[r]]
        if not avail_roots:
            break
        best_r = min(avail_roots, key=lambda r: (counts.get(r, 0), root_order.index(r)))
        chosen.append(buckets[best_r].pop(0))
        counts[best_r] = counts.get(best_r, 0) + 1
    chosen_ids = {eid for eid, _ep in chosen}
    rnd_items = [(eid, ep) for eid, ep, _eh, _rr in items if eid not in chosen_ids]
    return (
        (l_id, *(eid for eid, _ep in chosen)),
        tuple(eid for eid, _ep in rnd_items),
        (int(lead_pid), *(ep for _eid, ep in chosen)),
        tuple(ep for _eid, ep in rnd_items),
    )


def select_topology_balanced_pids(
    lead_pid: int,
    lead_root: str,
    worker_entries: list[dict],
    cap_gpus: int,
    *,
    lead_host: str | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Partition ``lead_pid`` + ``worker_entries`` into ``(capture_pids, round_pids)`` balanced across PCIe root ports."""
    _cids, _rids, cpids, rpids = select_topology_balanced_workers(
        lead_pid, lead_root, worker_entries, cap_gpus, lead_host=lead_host,
    )
    return cpids, rpids


class ElasticScheduler:
    """Lead-side adaptive capture/round GPU role partitioner with EMA timing feedback."""

    def __init__(
        self,
        work: Path,
        sig: str,
        *,
        enabled: bool = True,
        lead_pid: int | None = None,
        lead_host: str | None = None,
        lead_pcie_root: str | None = None,
        idle_min: float = 5.0,
        ema_alpha: float = 0.35,
        live_workers_fn: Callable[[Path, float], list[dict]] | None = None,
        log_fn: Callable[[str], None] | None = None,
    ):
        self.work = Path(work)
        self.sig = str(sig)
        self.enabled = bool(enabled and elastic_sched_enabled())
        self.lead_pid = int(os.getpid() if lead_pid is None else lead_pid)
        self.lead_host = str(platform.node() if lead_host is None else lead_host)
        self.lead_id = worker_id(self.lead_host, self.lead_pid)
        self.lead_pcie_root = str(gpu_pcie_root_group() if lead_pcie_root is None else lead_pcie_root)
        self.idle_min = max(1.0, float(idle_min))
        self.ema_alpha = min(0.9, max(0.05, float(ema_alpha)))
        self._live_workers_fn = live_workers_fn or (lambda w, m: live_workers(w, m))
        self._log_fn = log_fn
        self._cap_ema: float | None = None
        self._round_ema: float | None = None
        self._stolen_cap_ema: float = 0.0
        self._last_plan: ElasticPlan | None = None
        self._opened_at: dict[int, float] = {}
        self._last_done_at: float | None = None

    @property
    def last_plan(self) -> ElasticPlan | None:
        return self._last_plan

    def record_timings(self, *, cap_sec: float | None = None, round_sec: float | None = None) -> None:
        """Update exponential moving averages of per-layer capture and rounding work (card-seconds)."""
        a = self.ema_alpha
        if cap_sec is not None and cap_sec > 0.0:
            self._cap_ema = float(cap_sec) if self._cap_ema is None else (a * float(cap_sec) + (1.0 - a) * self._cap_ema)
        if round_sec is not None and round_sec > 0.0:
            self._round_ema = (
                float(round_sec) if self._round_ema is None else (a * float(round_sec) + (1.0 - a) * self._round_ema)
            )

    def record_capture_wall(
        self,
        cap_wall_sec: float,
        *,
        slice_secs_by_pid: dict[int | str, float] | None = None,
    ) -> None:
        """Record one layer's capture work (card-seconds) and update ``_cap_ema`` + stolen-capture EMA.

        When ``slice_secs_by_pid`` is supplied (exact measured per-worker slice durations from sharded
        capture, keyed by ``'host:pid'`` or legacy integer ``pid``), uses the true sum of slice durations
        rather than ``cap_wall_sec * cap_gpus``, and tracks capture card-seconds stolen by rounding-affinity
        workers so ``sync_pending`` never double-counts stolen capture time as rounding work.
        """
        if slice_secs_by_pid:
            true_cap = sum(max(0.0, float(v)) for v in slice_secs_by_pid.values())
            if true_cap > 0.0:
                self.record_timings(cap_sec=true_cap)
                stolen = 0.0
                if self._last_plan is not None and (self._last_plan.round_ids or self._last_plan.round_pids):
                    rnd_ids = set(self._last_plan.round_ids)
                    rnd_pids = {int(p) for p in self._last_plan.round_pids}
                    for wk, v in slice_secs_by_pid.items():
                        is_rnd = (wk in rnd_ids) if isinstance(wk, str) else (int(wk) in rnd_pids)
                        if is_rnd:
                            stolen += max(0.0, float(v))
                a = self.ema_alpha
                self._stolen_cap_ema = (
                    stolen if self._stolen_cap_ema == 0.0 else (a * stolen + (1.0 - a) * self._stolen_cap_ema)
                )
                return
        if cap_wall_sec <= 0.0:
            return
        cap_g = max(1, int(self._last_plan.cap_gpus)) if self._last_plan is not None else 1
        self.record_timings(cap_sec=float(cap_wall_sec) * float(cap_g))

    def sync_pending(self, pending_layers: list[int] | tuple[int, ...], *, now: float | None = None) -> None:
        """Track newly opened and freshly assembled pending layers to feed split-invariant ``_round_ema``."""
        t_now = float(time.monotonic() if now is None else now)
        cur = {int(l) for l in pending_layers}
        finished = sorted(l for l in self._opened_at if l not in cur)
        if finished:
            rnd_g = (
                max(1, int(self._last_plan.round_gpus or self._last_plan.n_gpus))
                if self._last_plan is not None
                else 1
            )
            n_fin = len(finished)
            stolen_per_layer = self._stolen_cap_ema / float(n_fin)
            for l in finished:
                opened = self._opened_at.pop(l)
                base_t = max(opened, self._last_done_at) if self._last_done_at is not None else opened
                dt_wall = max(0.01, (t_now - base_t) / float(n_fin))
                raw_rnd = dt_wall * float(rnd_g)
                eff_rnd = max(dt_wall * 0.5, raw_rnd - stolen_per_layer)
                self.record_timings(round_sec=eff_rnd)
            self._last_done_at = t_now
        for l in sorted(cur):
            self._opened_at.setdefault(l, t_now)
        if not cur:
            self._last_done_at = None

    def refresh(
        self,
        *,
        window: int,
        pending_count: int,
        pending_layers: list[int] | tuple[int, ...] | None = None,
        workers: list[dict] | None = None,
        persist: bool = True,
    ) -> ElasticPlan:
        """Recompute and optionally publish the elastic role partition for the current fleet state."""
        if pending_layers is not None:
            self.sync_pending(pending_layers)
        w_entries = list(self._live_workers_fn(self.work, self.idle_min) if workers is None else workers)
        w_entries.sort(
            key=lambda e: (float(e.get("t_start", 0.0)), str(e.get("host") or self.lead_host), int(e["pid"]))
        )
        non_lead = [
            (worker_id(str(e.get("host") or "").strip() or self.lead_host, int(e["pid"])), int(e["pid"]))
            for e in w_entries
            if worker_id(str(e.get("host") or "").strip() or self.lead_host, int(e["pid"])) != self.lead_id
        ]
        worker_ids = [wid for wid, _pid in non_lead]
        worker_pids = [pid for _wid, pid in non_lead]
        n_gpus = 1 + len(non_lead)
        win = max(1, int(window))
        pend = max(0, int(pending_count))

        if not self.enabled:
            plan = ElasticPlan(
                enabled=False, n_gpus=n_gpus, cap_gpus=n_gpus, round_gpus=0, reason="disabled",
                capture_pids=(self.lead_pid, *worker_pids), round_pids=(),
                capture_ids=(self.lead_id, *worker_ids), round_ids=(),
                pending_count=pend, window=win,
            )
        elif n_gpus < 4:
            plan = ElasticPlan(
                enabled=False, n_gpus=n_gpus, cap_gpus=n_gpus, round_gpus=0, reason="small_fleet",
                capture_pids=(self.lead_pid, *worker_pids), round_pids=(),
                capture_ids=(self.lead_id, *worker_ids), round_ids=(),
                pending_count=pend, window=win,
            )
        elif win < 2:
            plan = ElasticPlan(
                enabled=False, n_gpus=n_gpus, cap_gpus=n_gpus, round_gpus=0, reason="sync_window",
                capture_pids=(self.lead_pid, *worker_pids), round_pids=(),
                capture_ids=(self.lead_id, *worker_ids), round_ids=(),
                pending_count=pend, window=win,
            )
        else:
            c_gpus = compute_capture_pool_size(n_gpus, win, cap_sec=self._cap_ema, round_sec=self._round_ema)
            if c_gpus >= n_gpus:
                plan = ElasticPlan(
                    enabled=False, n_gpus=n_gpus, cap_gpus=n_gpus, round_gpus=0, reason="all_capture",
                    capture_pids=(self.lead_pid, *worker_pids), round_pids=(),
                    capture_ids=(self.lead_id, *worker_ids), round_ids=(),
                    pending_count=pend, window=win,
                )
            else:
                cap_ids, rnd_ids, cap_pids, rnd_pids = select_topology_balanced_workers(
                    self.lead_pid, self.lead_pcie_root, w_entries, c_gpus, lead_host=self.lead_host,
                )
                why = "ema_balanced" if (self._cap_ema is not None and self._round_ema is not None) else "default_split"
                plan = ElasticPlan(
                    enabled=True, n_gpus=n_gpus, cap_gpus=len(cap_ids), round_gpus=len(rnd_ids),
                    reason=why, capture_pids=cap_pids, round_pids=rnd_pids,
                    capture_ids=cap_ids, round_ids=rnd_ids,
                    pending_count=pend, window=win,
                )

        prev = self._last_plan
        changed = (
            prev is None
            or prev.enabled != plan.enabled
            or prev.cap_gpus != plan.cap_gpus
            or prev.round_gpus != plan.round_gpus
        )
        self._last_plan = plan
        if changed and plan.enabled and self._log_fn is not None:
            self._log_fn(
                f"elastic scheduler: {plan.cap_gpus} capture-affinity / {plan.round_gpus} round-affinity GPUs "
                f"(N={plan.n_gpus}, window={plan.window}, reason={plan.reason})"
            )
        if persist:
            write_elastic_state(self.work, self.sig, plan)
        return plan

    def cleanup(self) -> None:
        try:
            (self.work / ELASTIC_STATE_FILE).unlink(missing_ok=True)
        except OSError:
            pass
