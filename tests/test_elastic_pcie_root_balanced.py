# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for PCIe root-port-balanced ElasticScheduler capture/round partitioning."""
from __future__ import annotations

from pathlib import Path

from fitq.convert.elastic_sched import ElasticScheduler, select_topology_balanced_pids
from fitq.convert.runtime.workers import parse_pcie_root_from_sysfs


def test_parse_pcie_root_from_sysfs_distinguishes_plx_switches_and_root_buses() -> None:
    p0 = "/sys/devices/pci0000:00/0000:00:02.0/0000:02:00.0/0000:03:04.0/0000:04:00.0"
    p1 = "/sys/devices/pci0000:00/0000:00:02.0/0000:02:00.0/0000:03:0c.0/0000:06:00.0"
    p4 = "/sys/devices/pci0000:00/0000:00:03.0/0000:09:00.0/0000:0a:08.0/0000:0c:00.0"
    p7 = "/sys/devices/pci0000:00/0000:00:03.0/0000:09:00.0/0000:0a:14.0/0000:0f:00.0"
    assert parse_pcie_root_from_sysfs(p0) == "pci0000:00/0000:00:02.0"
    assert parse_pcie_root_from_sysfs(p1) == "pci0000:00/0000:00:02.0"
    assert parse_pcie_root_from_sysfs(p4) == "pci0000:00/0000:00:03.0"
    assert parse_pcie_root_from_sysfs(p7) == "pci0000:00/0000:00:03.0"
    assert parse_pcie_root_from_sysfs("/invalid/path") == ""


def test_dual_plx_8gpu_spreads_capture_evenly_across_both_switches(tmp_path: Path) -> None:
    """On an 8-GPU dual-PLX host (0..3 on switch A, 4..7 on switch B), 4/4 split picks 2 per switch."""
    rA = "pci0000:00/0000:00:02.0"
    rB = "pci0000:00/0000:00:03.0"
    workers = [
        {"pid": 101, "t_start": 1.0, "pcie_root": rA},
        {"pid": 102, "t_start": 2.0, "pcie_root": rA},
        {"pid": 103, "t_start": 3.0, "pcie_root": rA},
        {"pid": 104, "t_start": 4.0, "pcie_root": rB},
        {"pid": 105, "t_start": 5.0, "pcie_root": rB},
        {"pid": 106, "t_start": 6.0, "pcie_root": rB},
        {"pid": 107, "t_start": 7.0, "pcie_root": rB},
    ]
    sched = ElasticScheduler(
        tmp_path,
        "sig_topo",
        lead_pid=100,
        lead_pcie_root=rA,
        live_workers_fn=lambda _w, _m: workers,
    )
    plan = sched.refresh(window=5, pending_count=2)
    assert plan.enabled is True
    assert (plan.cap_gpus, plan.round_gpus) == (4, 4)
    pid_root = {100: rA, **{w["pid"]: w["pcie_root"] for w in workers}}
    cap_roots = [pid_root[p] for p in plan.capture_pids]
    rnd_roots = [pid_root[p] for p in plan.round_pids]
    assert cap_roots.count(rA) == 2 and cap_roots.count(rB) == 2
    assert rnd_roots.count(rA) == 2 and rnd_roots.count(rB) == 2


def test_fallback_order_preserved_when_no_topology_present() -> None:
    workers = [{"pid": 200 + i, "t_start": float(i)} for i in range(7)]
    cap, rnd = select_topology_balanced_pids(100, "", workers, 4)
    assert cap == (100, 200, 201, 202)
    assert rnd == (203, 204, 205, 206)
