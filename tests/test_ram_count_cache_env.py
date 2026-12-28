"""Unit tests for the ``FITQ_RAM_COUNT_RECLAIMABLE_CACHE`` enable knob (local-only).

``runner.available_host_ram_bytes`` reads the knob itself, so it applies to every host-RAM budget.
Unset/0 must keep raw semantics.
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from fitq.convert.runner import count_reclaimable_cache_env  # noqa: E402


def test_unset_is_false(monkeypatch):
    monkeypatch.delenv("FITQ_RAM_COUNT_RECLAIMABLE_CACHE", raising=False)
    assert count_reclaimable_cache_env() is False


def test_zero_and_garbage_are_false(monkeypatch):
    for v in ("0", "", " ", "yes", "true", "11"):
        monkeypatch.setenv("FITQ_RAM_COUNT_RECLAIMABLE_CACHE", v)
        assert count_reclaimable_cache_env() is False, v


def test_one_is_true(monkeypatch):
    monkeypatch.setenv("FITQ_RAM_COUNT_RECLAIMABLE_CACHE", "1")
    assert count_reclaimable_cache_env() is True


def test_gauge_wire_passes_flag(monkeypatch, tmp_path):
    # The gauge must forward the knob: with a cache-heavy fake cgroup and env=1 the
    # "available" it reports discounts the clean file cache (same arithmetic as the
    # 039 unit case); with env unset it keeps the raw sub-GiB value.
    from fitq.convert.runner import host_ram_status_bytes

    mi = tmp_path / "meminfo"
    mi.write_text("MemTotal: 126000000 kB\nMemAvailable: 104857600 kB\n", encoding="ascii", newline="\n")
    cg = tmp_path / "cg"
    cg.mkdir()
    (cg / "memory.max").write_text("40802189312\n", encoding="ascii", newline="\n")
    (cg / "memory.current").write_text("40265318400\n", encoding="ascii", newline="\n")
    (cg / "memory.stat").write_text(
        "anon 3145728000\nfile 36504264320\nfile_dirty 0\nfile_writeback 0\n", encoding="ascii", newline="\n"
    )
    monkeypatch.setattr("fitq.convert.runner._CGROUP_V2_MAX_PATH", cg / "memory.max")
    monkeypatch.setattr("fitq.convert.runner._CGROUP_V2_CUR_PATH", cg / "memory.current")
    # The gauge also checks v1 limits and the process's cgroup ancestors.
    monkeypatch.setattr("fitq.convert.runner._CGROUP_V1_LIM_PATH", tmp_path / "missing")
    monkeypatch.setattr("fitq.convert.runner._PROC_CGROUP_PATH", tmp_path / "missing")
    monkeypatch.setattr("fitq.convert.runner._PROC_MEMINFO_PATH", mi)
    monkeypatch.delenv("FITQ_MAX_HOST_RAM_BYTES", raising=False)

    monkeypatch.delenv("FITQ_RAM_COUNT_RECLAIMABLE_CACHE", raising=False)
    used_raw, total_raw, avail_raw = host_ram_status_bytes()
    monkeypatch.setenv("FITQ_RAM_COUNT_RECLAIMABLE_CACHE", "1")
    used_cc, total_cc, avail_cc = host_ram_status_bytes()

    assert avail_raw == 536870912, avail_raw           # raw 0.5 GiB scope term binds
    assert avail_cc == 37041135232, avail_cc           # corrected 34.5 GiB scope term
    assert total_raw == total_cc
    assert used_raw > used_cc                          # gauge no longer overstates usage


def test_knob_reaches_callers_that_pass_no_flag(monkeypatch, tmp_path):
    # Numbers from a container with a 24 GiB limit after 31 GB of files had been read: all of it was page cache.
    from fitq.convert import hout_plan, runner
    from fitq.convert.runtime import streamio

    gib = 1 << 30
    (tmp_path / "meminfo").write_text(f"MemTotal: {122 * gib // 1024} kB\nMemAvailable: {111 * gib // 1024} kB\n", encoding="ascii")
    (tmp_path / "memory.max").write_text(f"{24 * gib}\n", encoding="ascii")
    (tmp_path / "memory.current").write_text(f"{24 * gib}\n", encoding="ascii")
    (tmp_path / "memory.stat").write_text(f"anon {gib // 2}\ninactive_file {23 * gib}\n", encoding="ascii")
    monkeypatch.setattr(runner, "_PROC_MEMINFO_PATH", tmp_path / "meminfo")
    monkeypatch.setattr(runner, "_CGROUP_V2_MAX_PATH", tmp_path / "memory.max")
    monkeypatch.setattr(runner, "_CGROUP_V2_CUR_PATH", tmp_path / "memory.current")
    monkeypatch.setattr(runner, "_CGROUP_V1_LIM_PATH", tmp_path / "none")
    monkeypatch.setattr(runner, "_PROC_CGROUP_PATH", tmp_path / "none")
    monkeypatch.delenv("FITQ_MAX_HOST_RAM_BYTES", raising=False)
    callers = (runner.available_host_ram_bytes, hout_plan._mem_available, streamio._mem_available)

    monkeypatch.delenv("FITQ_RAM_COUNT_RECLAIMABLE_CACHE", raising=False)
    assert [f() for f in callers] == [0, 0, 0]
    monkeypatch.setenv("FITQ_RAM_COUNT_RECLAIMABLE_CACHE", "1")
    assert [f() for f in callers] == [23 * gib] * 3
