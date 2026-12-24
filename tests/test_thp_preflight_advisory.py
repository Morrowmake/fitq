# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 0xSandberg
"""check_thp_advisory: warns on stall-capable transparent-hugepage states, silent elsewhere, never raises."""
import pytest

from fitq.convert.runtime.preflight import check_thp_advisory


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def _enabled(tmp_path, text):
    return _write(tmp_path, "enabled", text)


def _defrag(tmp_path, text):
    return _write(tmp_path, "defrag", text)


def test_missing_enabled_file_is_silent(tmp_path):
    assert check_thp_advisory(enabled_path=str(tmp_path / "absent")) == []


def test_always_defrag_missing_keeps_enabled_only_behavior(tmp_path):
    warns = check_thp_advisory(enabled_path=_enabled(tmp_path, "always [always] madvise never\n"))
    assert len(warns) == 1
    assert "cannot help" in warns[0]
    assert "host" in warns[0]


@pytest.mark.parametrize("defrag_text", ["always defer defer+madvise madvise never [always]\n",
                                         "always defer defer+madvise [madvise] never\n"])
def test_always_warns_when_defrag_allows_direct_compaction(tmp_path, defrag_text):
    warns = check_thp_advisory(enabled_path=_enabled(tmp_path, "always [always] madvise never\n"),
                               defrag_path=_defrag(tmp_path, defrag_text))
    assert len(warns) == 1
    assert "cannot help" in warns[0]


def test_always_warns_when_defrag_is_defer_plus_madvise(tmp_path):
    # defer+madvise still direct-compacts MADV_HUGEPAGE-marked regions — numpy creates exactly
    # those when the hugepage env is enabled — so this is stall-capable, not a false alarm.
    warns = check_thp_advisory(enabled_path=_enabled(tmp_path, "always [always] madvise never\n"),
                               defrag_path=_defrag(tmp_path, "always [defer+madvise] madvise never\n"))
    assert len(warns) == 1
    assert "defer+madvise" in warns[0]


def test_always_garbled_defrag_treated_as_missing(tmp_path):
    warns = check_thp_advisory(enabled_path=_enabled(tmp_path, "always [always] madvise never\n"),
                               defrag_path=_defrag(tmp_path, "no brackets here\n"))
    assert len(warns) == 1


@pytest.mark.parametrize("defrag_text", ["always [defer] defer+madvise madvise never\n",
                                         "always defer defer+madvise madvise [never]\n"])
def test_always_silent_when_defrag_blocks_direct_compaction(tmp_path, defrag_text):
    # 170hx false-alarm case: enabled=[always] with deferred/no direct compaction does not stall.
    assert check_thp_advisory(enabled_path=_enabled(tmp_path, "always [always] madvise never\n"),
                              defrag_path=_defrag(tmp_path, defrag_text)) == []


@pytest.mark.parametrize("env", [{}, {"NUMPY_MADVISE_HUGEPAGE": "1"}, {"NUMPY_MADVISE_HUGEPAGE": "true"}])
def test_madvise_unmitigated_warns(tmp_path, env):
    warns = check_thp_advisory(enabled_path=_enabled(tmp_path, "always [madvise] never\n"), env=env)
    assert len(warns) == 1
    assert "NUMPY_MADVISE_HUGEPAGE=0" in warns[0]


def test_madvise_warns_when_defrag_is_defer_plus_madvise(tmp_path):
    warns = check_thp_advisory(enabled_path=_enabled(tmp_path, "always [madvise] never\n"),
                               defrag_path=_defrag(tmp_path, "always [defer+madvise] madvise never\n"),
                               env={})
    assert len(warns) == 1
    assert "NUMPY_MADVISE_HUGEPAGE=0" in warns[0]


def test_madvise_silent_when_defrag_is_never(tmp_path):
    assert check_thp_advisory(enabled_path=_enabled(tmp_path, "always [madvise] never\n"),
                              defrag_path=_defrag(tmp_path, "always defer defer+madvise madvise [never]\n")) == []


def test_madvise_silent_when_defrag_is_defer(tmp_path):
    assert check_thp_advisory(enabled_path=_enabled(tmp_path, "always [madvise] never\n"),
                              defrag_path=_defrag(tmp_path, "always [defer] defer+madvise madvise never\n")) == []


@pytest.mark.parametrize("env", [{"NUMPY_MADVISE_HUGEPAGE": "0"}, {"NUMPY_MADVISE_HUGEPAGE": "false"}])
def test_madvise_mitigated_is_silent_even_with_stall_capable_defrag(tmp_path, env):
    assert check_thp_advisory(enabled_path=_enabled(tmp_path, "always [madvise] never\n"),
                              defrag_path=_defrag(tmp_path, "[always]\n"), env=env) == []


def test_madvise_unrecognized_env_value_is_silent(tmp_path):
    assert check_thp_advisory(enabled_path=_enabled(tmp_path, "always [madvise] never\n"),
                              env={"NUMPY_MADVISE_HUGEPAGE": "2"}) == []


def test_never_is_silent_even_with_stall_capable_defrag(tmp_path):
    assert check_thp_advisory(enabled_path=_enabled(tmp_path, "always madvise [never]\n"),
                              defrag_path=_defrag(tmp_path, "[always]\n")) == []


def test_garbage_enabled_content_is_silent(tmp_path):
    assert check_thp_advisory(enabled_path=_enabled(tmp_path, "")) == []
    assert check_thp_advisory(enabled_path=_enabled(tmp_path, "no brackets here\n")) == []
