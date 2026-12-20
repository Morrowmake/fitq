"""Unit tests for the ``FITQ_RAM_COUNT_RECLAIMABLE_CACHE`` enable knob (local-only).

The knob gates ``count_reclaimable_cache=True`` at the MoE cross-layer pipeline guard
(``moe_pipe.resolve_moe_pipeline_plan`` / ``moe_pipe_effective_window`` /
``AsyncPartSaver``), the window upgrade resolver (``pipe_accel.resolve_moe_window_plan``)
and the live RAM gauge (``runner.host_ram_status_bytes``). Unset/0 must keep raw semantics.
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
