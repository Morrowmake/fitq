# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests verifying mid-layer capture slices never sleep-block on sibling base_counts."""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time

import torch

from fitq.convert.runtime import capshard as cs
from fitq.convert.runtime import workers


def test_cross_slice_pool_met_nonblocking_when_wait_for_siblings_false(tmp_path: Path, monkeypatch) -> None:
    """Mid-layer slices (wait_for_siblings=False) return immediately without sleeping on busy siblings,
    and still detect stop_at non-blockingly on subsequent batches once sibling base_counts land."""
    d = tmp_path / "L016"
    d.mkdir()
    b0 = torch.tensor([6, 6, 6, 6], dtype=torch.long)
    b1 = torch.tensor([6, 6, 6, 6], dtype=torch.long)
    cs.save_slice_counts(cs.base_counts_path(d, 0), b0)

    claim1 = d / "s001.claim"
    claim1.write_text(json.dumps({"host": "localhost", "pid": os.getpid()}))
    monkeypatch.setattr(workers, "claim_owner", lambda p: "busy" if Path(p) == claim1 else "none")
    monkeypatch.delenv("FITQ_BASE_COUNTS_SYNC_TIMEOUT", raising=False)

    cache: dict = {}
    t0 = time.monotonic()
    met0 = cs.cross_slice_pool_met(
        d, 2, 0, b0, torch.zeros(4, dtype=torch.long), 10, cache=cache, wait_for_siblings=False,
    )
    dt = time.monotonic() - t0
    assert met0 is False
    assert dt < 0.15  # zero barrier stall!

    # Once sibling publishes base_counts naturally, next batch immediately sees stop_at met non-blockingly!
    cs.save_slice_counts(cs.base_counts_path(d, 1), b1)
    met1 = cs.cross_slice_pool_met(
        d, 2, 0, b0, torch.zeros(4, dtype=torch.long), 10, cache=cache, wait_for_siblings=False,
    )
    assert met1 is True


def test_cross_slice_pool_met_still_waits_on_last_pool_layer(tmp_path: Path, monkeypatch) -> None:
    """On last_pool_layer (wait_for_siblings=True), slice 0 waits for live busy sibling so pool fwd can skip."""
    d = tmp_path / "L039"
    d.mkdir()
    b0 = torch.tensor([6, 6, 6, 6], dtype=torch.long)
    b1 = torch.tensor([6, 6, 6, 6], dtype=torch.long)
    cs.save_slice_counts(cs.base_counts_path(d, 0), b0)

    claim1 = d / "s001.claim"
    claim1.write_text(json.dumps({"host": "localhost", "pid": os.getpid()}))
    monkeypatch.setattr(workers, "claim_owner", lambda p: "busy" if Path(p) == claim1 else "none")

    def _pub():
        time.sleep(0.15)
        cs.save_slice_counts(cs.base_counts_path(d, 1), b1)

    th = threading.Thread(target=_pub)
    th.start()
    try:
        met = cs.cross_slice_pool_met(
            d, 2, 0, b0, torch.zeros(4, dtype=torch.long), 10, cache={}, wait_for_siblings=True,
        )
    finally:
        th.join()
    assert met is True
