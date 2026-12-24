# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""One process of ``test_shards_here.py``: runs sensitivity command lines one after another, like one machine would.

``python -m tests._shard_worker '{"kind": KIND, "dir": DIR, "runs": [[ARG, ...], ...], "kill_at": N}'``
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import sys

import pytest
import torch


def main(job: dict) -> int:
    torch.set_num_threads(1)
    from fitq.budget import fisher_sens, looped_hybrid_sens

    patch = pytest.MonkeyPatch()
    entry, extra = fisher_sens.main, []
    if job["kind"] == "loop":
        from tests.test_all_adapters_fitq2 import _install_stub_inkling2_loop_module, _tiny_loop_settings

        _install_stub_inkling2_loop_module(patch)
        entry, extra = looped_hybrid_sens.main, ["--model-settings", str(_tiny_loop_settings(Path(job["dir"]), patch))]
    if job.get("kill_at"):
        save, count = fisher_sens._save_chunk_ckpt, [0]

        def save_then_die(*a, **k):
            save(*a, **k)
            count[0] += 1
            if count[0] == int(job["kill_at"]):
                os.kill(os.getpid(), signal.SIGKILL)

        patch.setattr(fisher_sens, "_save_chunk_ckpt", save_then_die)
    for argv in job["runs"]:
        rc = entry([*argv, *extra])
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main(json.loads(sys.argv[1])))
