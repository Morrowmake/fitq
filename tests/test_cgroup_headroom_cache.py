"""Opt-in reclaimable-file-cache correction for cgroup headroom.

Covers fitq/convert/runner.py: ``_reclaimable_file_cache_bytes``, the optional
``stat_p`` parameter of ``_cgroup_headroom``, and the ``count_reclaimable_cache``
flag of ``available_host_ram_bytes``. Contract: the DEFAULT path (no stat / flag
unset) stays byte-identical to the historical raw ``max(0, lim - cur)`` semantics;
the correction only ever RAISES the headroom toward the truth, never above the
limit, and falls back to raw when ``memory.stat`` is missing or unparseable.
The v2 arithmetic fallback also excludes the ``shmem`` field: cgroup v2's
``file`` counter includes tmpfs/shmem, which is not drop-behind cache.
"""
import pytest

from fitq.convert import runner


def _mk_cgroup(root, name="cg", lim=100, cur=90, stat=None, v1=False):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    if v1:
        (d / "memory.limit_in_bytes").write_text(str(lim), encoding="ascii")
        (d / "memory.usage_in_bytes").write_text(str(cur), encoding="ascii")
    else:
        (d / "memory.max").write_text(str(lim), encoding="ascii")
        (d / "memory.current").write_text(str(cur), encoding="ascii")
    if stat is not None:
        (d / "memory.stat").write_text(stat, encoding="ascii")
    return d


V2_STAT = "anon 100\nsock 4\nfile 70\nfile_dirty 5\nfile_writeback 5\n"  # clean = 60
V1_STAT = "cache 200\nrss 100\ninactive_file 60\nactive_file 130\n"  # inactive = 60


def test_raw_default_unchanged(tmp_path):
    d = _mk_cgroup(tmp_path, stat=V2_STAT)
    assert runner._cgroup_headroom(d / "memory.max", d / "memory.current") == 10
    assert runner._cgroup_headroom(d / "memory.max", d / "memory.current", None) == 10


def test_v2_arithmetic_subtracts_clean_file(tmp_path):
    d = _mk_cgroup(tmp_path, stat=V2_STAT)  # cur 90 - clean 60 = 30 effective
    assert runner._cgroup_headroom(d / "memory.max", d / "memory.current", d / "memory.stat") == 70


def test_v1_inactive_file(tmp_path):
    d = _mk_cgroup(tmp_path, stat=V1_STAT, v1=True)
    assert runner._cgroup_headroom(d / "memory.limit_in_bytes", d / "memory.usage_in_bytes", d / "memory.stat") == 70


def test_inactive_file_preferred_over_v2_fields(tmp_path):
    # inactive_file 60 vs (file 80 - 0 - 0) = 80 -> must use 60, giving 70 not 90.
    both = "file 80\nfile_dirty 0\nfile_writeback 0\ninactive_file 60\nactive_file 20\n"
    d = _mk_cgroup(tmp_path, stat=both)
    assert runner._cgroup_headroom(d / "memory.max", d / "memory.current", d / "memory.stat") == 70


def test_missing_stat_file_falls_back_raw(tmp_path):
    d = _mk_cgroup(tmp_path, stat=V2_STAT)
    assert runner._cgroup_headroom(d / "memory.max", d / "memory.current", d / "nope.stat") == 10


def test_malformed_stat_falls_back_raw(tmp_path):
    d = _mk_cgroup(tmp_path, stat="garbage\nnothex here\n")
    assert runner._cgroup_headroom(d / "memory.max", d / "memory.current", d / "memory.stat") == 10


def test_dirty_exceeding_file_floors_at_zero(tmp_path):
    bad = "file 5\nfile_dirty 10\nfile_writeback 0\n"  # 5 - 10 = -5 -> clean 0
    d = _mk_cgroup(tmp_path, stat=bad)
    assert runner._cgroup_headroom(d / "memory.max", d / "memory.current", d / "memory.stat") == 10


def test_corrected_never_above_limit(tmp_path):
    d = _mk_cgroup(tmp_path, lim=100, cur=20, stat="file 15\nfile_dirty 0\nfile_writeback 0\n")
    hr = runner._cgroup_headroom(d / "memory.max", d / "memory.current", d / "memory.stat")
    assert hr == 95 and hr <= 100


def _mk_meminfo(path, avail_kb=1_000_000):
    path.write_text(f"MemTotal:       2000000 kB\nMemAvailable:   {avail_kb} kB\n", encoding="ascii")


def test_available_default_raw_and_flag_corrected(tmp_path, monkeypatch):
    monkeypatch.delenv("FITQ_MAX_HOST_RAM_BYTES", raising=False)
    mi = tmp_path / "meminfo"
    _mk_meminfo(mi)
    d = _mk_cgroup(tmp_path, stat=V2_STAT)
    kw = dict(meminfo_path=mi, cgroup_v2_max=d / "memory.max", cgroup_v2_cur=d / "memory.current")
    assert runner.available_host_ram_bytes(**kw) == 10          # default: raw, byte-identical
    assert runner.available_host_ram_bytes(count_reclaimable_cache=True, **kw) == 70


def test_available_proc_walk_flag(tmp_path, monkeypatch):
    monkeypatch.delenv("FITQ_MAX_HOST_RAM_BYTES", raising=False)
    mi = tmp_path / "meminfo"
    _mk_meminfo(mi)
    root = tmp_path / "cgroup"
    _mk_cgroup(root, stat=V2_STAT)  # root/cg/...
    pcg = tmp_path / "self.cgroup"
    pcg.write_text("0::/cg\n", encoding="ascii")
    kw = dict(meminfo_path=mi, proc_cgroup_path=pcg, cgroup_v2_root=root, cgroup_v1_mem_root=tmp_path / "nov1")
    assert runner.available_host_ram_bytes(**kw) == 10
    assert runner.available_host_ram_bytes(count_reclaimable_cache=True, **kw) == 70


SHMEM_STAT = "anon 100\nsock 4\nfile 70\nfile_dirty 5\nfile_writeback 5\nshmem 40\n"  # clean = 20


def test_v2_fallback_subtracts_shmem(tmp_path):
    # Shmem-heavy fixture with no inactive_file -> the v2 arithmetic fallback runs.
    # Pre-fix this counted clean shmem as reclaimable file cache (70 - 5 - 5 = 60,
    # headroom 70); subtracting the shmem field gives clean 20 and headroom 30.
    d = _mk_cgroup(tmp_path, stat=SHMEM_STAT)
    assert runner._cgroup_headroom(d / "memory.max", d / "memory.current", d / "memory.stat") == 30


def test_inactive_file_path_ignores_shmem(tmp_path):
    # The preferred inactive_file path is unchanged by the shmem correction:
    # inactive_file 60 wins outright and the arithmetic terms (including shmem)
    # are never consulted. 100 - (90 - 60) = 70.
    both = "file 80\nfile_dirty 0\nfile_writeback 0\nshmem 30\ninactive_file 60\nactive_file 20\n"
    d = _mk_cgroup(tmp_path, stat=both)
    assert runner._cgroup_headroom(d / "memory.max", d / "memory.current", d / "memory.stat") == 70
