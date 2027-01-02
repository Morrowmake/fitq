# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Conversion clock: GPU-seconds per phase summed over every job of one conversion, stored in
`<work>/clock.json`, format "convclock/1":

    {"format": "convclock/1", "model", "moe", "bits", "code", "effort", "weights_packed", "layers_done",
     "layers_total", "complete", "phases": {...}, "jobs": [{"start", "end", "host", "gpu", "cards", "power_cap_w",
     "site", "phases": {...}}]}

Phases (seconds x cards; one card per job): statistics (output statistics, child process fitq.convert.hout_run), capture
(calibration forwards + input statistics), rounding (LDLQ / two-sided feedback, plain 8-bit and int8 rows), packing
(the trellis search: every call of a code's encoder, timed between two card synchronisations), writing (the file),
other (the rest of the job's wall time: start-up, loading, checksums). The top-level phases are the sum of the jobs'
phases. The file is rewritten atomically at every phase boundary, so a killed job loses at most its open phase.
Nothing of this goes into the .fitq file (identical inputs give identical files)."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import torch

FORMAT = "convclock/1"
PHASES = ("statistics", "capture", "rounding", "packing", "writing", "other")
_PACK = [0.0]   # seconds inside code encoders in this process, resolved (packing_seconds)
_PENDING: list = []   # (start, end) CUDA events of card encoder calls not yet resolved
_PLOCK = threading.Lock()
_DEFER_TLS = threading.local()
_PENDING_FLUSH_THRESHOLD = 4096


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def defer_packing_flush():
    """Defer automatic ``packing_seconds()`` flushes on the current thread (e.g. multi-stream workers)."""
    depth = int(getattr(_DEFER_TLS, "depth", 0))
    _DEFER_TLS.depth = depth + 1
    try:
        yield
    finally:
        _DEFER_TLS.depth = depth


def flush_packing_if_full() -> bool:
    """Resolve pending CUDA packing events on the caller's thread when the buffer reached its threshold."""
    with _PLOCK:
        full = len(_PENDING) >= _PENDING_FLUSH_THRESHOLD
    if full:
        packing_seconds()
        return True
    return False


@contextmanager
def packing_timer(device):
    """Times one encoder call (the trellis search). On a GPU: CUDA events on the caller's stream, no host
    synchronisation (avoiding idle stalls while queueing wavefront targets and keeping concurrent rounding streams
    unblocked); resolved by packing_seconds() as the union of the calls' intervals (overlapping calls count once).
    Nothing here changes any result."""
    if torch.device(device).type != "cuda":
        t = time.perf_counter()
        try:
            yield
        finally:
            with _PLOCK:
                _PACK[0] += time.perf_counter() - t
        return
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    try:
        yield
    finally:
        e.record()
        deferred = int(getattr(_DEFER_TLS, "depth", 0)) > 0
        with _PLOCK:
            _PENDING.append((s, e))
            full = (not deferred) and len(_PENDING) >= _PENDING_FLUSH_THRESHOLD
        if full:   # bounded: resolve now on the main thread (never cross-stream sync from a worker)
            packing_seconds()


def packing_seconds() -> float:
    """Encoder seconds of this process so far (waits for the pending calls' end events, not for the whole card)."""
    with _PLOCK:
        ev = _PENDING[:]
        _PENDING.clear()
    if ev:
        for _, e in ev:
            e.synchronize()
        base = ev[0][0]
        iv = sorted((base.elapsed_time(s), base.elapsed_time(e)) for s, e in ev)
        tot, c0, c1 = 0.0, iv[0][0], iv[0][1]
        for a, b in iv[1:]:
            if a > c1:
                tot += c1 - c0
                c0, c1 = a, b
            else:
                c1 = max(c1, b)
        tot += c1 - c0
        with _PLOCK:
            _PACK[0] += tot / 1000.0
    return _PACK[0]


def _power_cap_w(device) -> float | None:
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return None
    if getattr(torch.version, "hip", None):
        return None
    p = torch.cuda.get_device_properties(torch.device(device))
    bus_id = getattr(p, "pci_bus_id", None)
    dev_id = getattr(p, "pci_device_id", None)
    if bus_id is None or dev_id is None:
        return None
    dom_id = getattr(p, "pci_domain_id", 0)
    if dom_id is None:
        dom_id = 0
    bus = f"{int(dom_id):08x}:{int(bus_id):02x}:{int(dev_id):02x}.0".upper()
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id,power.limit", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 2:
            continue
        b, w = parts[0], parts[1]
        if b.upper().endswith(bus[-12:]):
            try:
                return float(w)
            except ValueError:
                return None
    return None


class Clock:
    def __init__(self, work: Path, info: dict, device: str, t0: float):
        """info: model, moe, bits, code, effort, layers_total. t0: the job's start (time.time()). Several jobs may run
        at once on one work directory (card workers of one conversion): every save re-reads clock.json under a file
        lock and replaces only this job's entry (key host + pid + start)."""
        self.path = Path(work) / "clock.json"
        self.lock = Path(work) / "clock.lock"
        self.d = self._read() or dict(format=FORMAT, weights_packed=0, layers_done=0, complete=False, jobs=[])
        self.info = dict(info)
        site_name = os.environ.get("FITQ_SITE_NAME") or "local"
        self.t0 = t0
        self.job = dict(start=datetime.fromtimestamp(t0, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), end=utc(),
                        host=platform.node(), pid=os.getpid(),
                        gpu=torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else None,
                        cards=1, power_cap_w=_power_cap_w(device), site=site_name,
                        phases={k: 0.0 for k in PHASES})
        self._pending = {"weights_packed": 0}
        self._set: dict = {}
        self.save()

    def _read(self) -> dict | None:
        if not self.path.exists():
            return None
        d = json.loads(self.path.read_text())
        if d.get("format") != FORMAT:
            raise RuntimeError(f"{self.path}: format {d.get('format')!r}, expected {FORMAT!r}")
        return d

    def add(self, phase: str, secs: float):
        if phase not in PHASES:
            raise ValueError(f"clock: unknown phase {phase}")
        self.job["phases"][phase] += secs * self.job["cards"]

    @contextmanager
    def phase(self, name: str):
        """A phase of this job; encoder time inside it is booked as packing."""
        t, p = time.time(), packing_seconds()
        try:
            yield
        finally:
            dp = packing_seconds() - p
            self.add(name, time.time() - t - dp)
            self.add("packing", dp)
            self.save()

    def progress(self, layers_done: int | None = None, weights: int = 0, complete: bool | None = None):
        if layers_done is not None:
            self._set["layers_done"] = layers_done
        self._pending["weights_packed"] += int(weights)
        if complete is not None:
            self._set["complete"] = complete
        self.save()

    def save(self):
        if not self.path.parent.exists():
            return
        from fitq.convert.runtime.atomic import tmp_tag
        from fitq.convert.runtime.workers import file_lock

        j = self.job
        named = sum(v for k, v in j["phases"].items() if k != "other")
        j["phases"]["other"] = max(0.0, (time.time() - self.t0) * j["cards"] - named)
        j["end"] = utc()
        with file_lock(self.lock, stale_sec=60.0):
            d = self._read() or dict(format=FORMAT, weights_packed=0, layers_done=0, complete=False, jobs=[])
            d.update(self.info)
            d["weights_packed"] += self._pending["weights_packed"]
            self._pending["weights_packed"] = 0
            d.update(self._set)
            me = (j["host"], j["pid"], j["start"])
            d["jobs"] = [x for x in d["jobs"] if (x.get("host"), x.get("pid"), x.get("start")) != me] + [j]
            d["phases"] = {k: sum(x["phases"][k] for x in d["jobs"]) for k in PHASES}
            tmp = self.path.with_name(f"clock.json.{tmp_tag()}.tmp")
            tmp.write_text(json.dumps(d, indent=1))
            os.replace(tmp, self.path)
            self.d = d

    def summary(self) -> str:
        p = self.d["phases"]
        return (f"clock (card-s over {len(self.d['jobs'])} jobs): " + ", ".join(f"{k} {p[k]:.0f}" for k in PHASES) +
                f"; total {sum(p.values()):.0f}; {self.d['weights_packed'] / 1e9:.3f}e9 weights packed")
