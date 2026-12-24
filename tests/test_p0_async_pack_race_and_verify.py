# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression & planted-fault tests for P0 PendingExpertBatch thread-safety and fitq verify expert completeness."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time

import numpy as np
import pytest
import torch

from fitq.format import header as hx
from fitq.format.codes import CodeChoice
from fitq.format.expert_pack_async import PendingExpertBatch, _PackedItemPlan
from fitq.verify import _check_expert_completeness


def test_pending_expert_batch_concurrent_materialize_zero_dropped_records():
    """Concurrent callers racing materialize() MUST all receive every packed record (never [])."""
    choice = CodeChoice("fq3", effort="1x", snapshot="2.0-dev", starts=1)
    names = hx.Names(
        layers="model.layers.",
        experts="mlp.experts",
        head="lm_head.weight",
        embedding="model.embed_tokens.weight",
    )
    nr, nc = 2, 2
    nw = hx.words_per_stream(choice.V, choice.kS)
    n_items = 16
    plans: list[_PackedItemPlan] = []
    for i in range(n_items):
        n_words = nc * nr * nw
        host_flat = torch.zeros(1 + n_words, dtype=torch.int32)
        plans.append(
            _PackedItemPlan(
                choice=choice,
                common={
                    "name": f"mtp.layers.0.mlp.experts.{i}.down",
                    "layer": -1,
                    "shape": (nr * hx.TILE, nc * hx.TILE),
                    "s_row": torch.ones(nr * hx.TILE, dtype=torch.float32),
                    "sign_in": None,
                    "rot_in": 1,
                    "out_neg": None,
                    "rot_out": 1,
                    "role": "experts",
                },
                nr=nr,
                nc=nc,
                nw=nw,
                segments=[(host_flat, 0, 1, 0, nr)],
            )
        )

    batch = PendingExpertBatch(names=names, packed_plans=plans, events=[], est_bytes=1024)
    barrier = threading.Barrier(8)

    def _worker(_idx: int):
        barrier.wait()
        return batch.materialize()

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_worker, range(8)))

    for res in results:
        assert len(res) == n_items, f"dropped records under concurrent materialize(): got {len(res)}, want {n_items}"
        assert [r.name for r in res] == [f"mtp.layers.0.mlp.experts.{i}.down" for i in range(n_items)]


def test_verify_expert_completeness_detects_missing_down_proj_and_passes_complete():
    """Planted-fault RED control: fitq verify must fail when any decoder or MTP expert projection is missing."""
    names = hx.Names(
        layers="model.layers.",
        experts="mlp.experts",
        head="lm_head.weight",
        embedding="model.embed_tokens.weight",
    )
    tensors = {}
    for e in range(4):
        tensors[f"model.layers.0.mlp.experts.{e}.gate_up"] = {"kind": "packed", "layer": 0}
        tensors[f"model.layers.0.mlp.experts.{e}.down"] = {"kind": "packed", "layer": 0}
        tensors[f"mtp.layers.0.mlp.experts.{e}.gate_up"] = {"kind": "packed", "layer": -1}
        tensors[f"mtp.layers.0.mlp.experts.{e}.down"] = {"kind": "packed", "layer": -1}
    assert _check_expert_completeness(tensors, names) == []

    # Planted fault #1: drop 1 MTP down_proj (reproduces Step 3 failure mode!)
    bad_mtp = dict(tensors)
    del bad_mtp["mtp.layers.0.mlp.experts.2.down"]
    errs_mtp = _check_expert_completeness(bad_mtp, names)
    assert errs_mtp and any("mtp.0" in e and "incomplete" in e for e in errs_mtp)

    # Planted fault #2: drop an entire expert index (gap in 0..E-1)
    bad_gap = dict(tensors)
    del bad_gap["model.layers.0.mlp.experts.1.gate_up"]
    del bad_gap["model.layers.0.mlp.experts.1.down"]
    errs_gap = _check_expert_completeness(bad_gap, names)
    assert errs_gap and any("layer 0" in e and "contiguous" in e for e in errs_gap)

    # Planted fault #3: wrong kind for expert tensor
    bad_kind = dict(tensors)
    bad_kind["model.layers.0.mlp.experts.0.down"] = {"kind": "exact", "layer": 0}
    errs_kind = _check_expert_completeness(bad_kind, names)
    assert errs_kind and any("packed/plain8" in e for e in errs_kind)
