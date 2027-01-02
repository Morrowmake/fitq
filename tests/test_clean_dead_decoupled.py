# SPDX-License-Identifier: Apache-2.0
"""--clean-dead when a layer's parts are rounded kind by kind (``run_decoupled_expert_sweeps``): the sweep resolves
each expert's down input rotation ahead of its preparation, and for a cleaned expert that rotation has the kept width."""
from __future__ import annotations

from pathlib import Path

import pytest

from fitq.convert import cli_args, expert_post_fast
from tests.test_clean_dead_convert import _file_hashes, tiny  # noqa: F401  (fixture)
from tests.test_multi_output_convert import _base_driver_argv, _run_driver, cpu_trellis  # noqa: F401  (fixture)

SHARED_DOWN = ["--moe-experts", "onesided", "--tap-chunk", "4", "--capture-spill"]


def convert_twosided(tmp_path: Path, model_dir: Path, calib_dir: Path, tag: str, extra: list[str]) -> Path:
    """Dense linears two-sided, routed experts one-sided with the shared expert's output statistics for ``down``."""
    out = tmp_path / f"out_{tag}"
    argv = _base_driver_argv(model_dir, calib_dir, out, tmp_path / f"work_{tag}", rounding="twosided", extra=extra)
    _run_driver([x for x in argv if x != "--allow-split-groups"])
    return out


def watch_sweeps(monkeypatch) -> list[int]:
    """The number of parts of every call of the kind-by-kind sweep."""
    entered: list[int] = []
    sweeps = expert_post_fast.run_decoupled_expert_sweeps
    monkeypatch.setattr(expert_post_fast, "run_decoupled_expert_sweeps",
                        lambda **k: (entered.append(len(k["unsaved_tasks"])), sweeps(**k))[1])
    return entered


@pytest.mark.parametrize("cap", ["1", "2"])      # 2: experts of different kept widths rounded in one group
def test_cut_experts_through_the_kind_by_kind_sweep_give_the_same_package(tmp_path: Path, tiny, cpu_trellis, monkeypatch, cap):
    model_dir, calib_dir, _live = tiny
    monkeypatch.setitem(cli_args.DEFAULTS, "expert_chunk", 1)       # four parts in the layer's one tap chunk
    entered = watch_sweeps(monkeypatch)
    extra = [*SHARED_DOWN, "--clean-dead", "zero"]
    together = convert_twosided(tmp_path, model_dir, calib_dir, "together", extra)
    assert entered == []                                            # every expert fits the down limit: one batch
    monkeypatch.setenv("FITQ_MAX_EXPERT_BATCH", cap)                # more experts than the down limit: kind by kind
    swept = convert_twosided(tmp_path, model_dir, calib_dir, "swept", extra)
    assert entered == [4]
    assert _file_hashes(swept) == _file_hashes(together)
