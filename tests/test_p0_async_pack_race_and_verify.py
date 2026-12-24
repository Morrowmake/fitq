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


def test_verify_lpt_giant_shard_schedule_and_fault_red(tmp_path, monkeypatch):
    from pathlib import Path
    import torch
    from fitq import verify as fv
    from fitq.format import hash_scan, writer
    from fitq.format.header import NAMES_01
    from tests.test_fitq2_safetensors import Writer, _meta_v2

    # 1. Unit-test LPT scheduling + inner_workers >= 2 on 54-shard asymmetric layout (52x4 GiB + 2x70 GiB at tail).
    gib = 1 << 30
    fake_shards = [(i, Path(f"s{i}.safetensors"), 4 * gib, 64) for i in range(52)] + [
        (52, Path("s52.safetensors"), 70 * gib, 64),
        (53, Path("s53.safetensors"), 70 * gib, 64),
    ]
    sw, plan = fv._plan_shard_verify_schedule(fake_shards, n_workers=24)
    assert [p[0] for p in plan[:2]] == [52, 53], "giant tail shards must be scheduled first (LPT)"
    assert plan[0][4] >= 2 and plan[1][4] >= 2, "giant shards must get >= 2 inner workers for parallel SHA-256"
    assert all(p[4] == 1 for p in plan[2:]), "regular 4 GiB shards keep 1 inner worker"
    assert sw == 22, "shard_workers must account for extra giant-shard threads without oversubscribing"

    # Uniform all-giant shards (e.g. 30x10 GiB on 24 workers) must saturate cores without collapsing shard_workers.
    all_giant = [(i, Path(f"g{i}.safetensors"), 10 * gib, 64) for i in range(30)]
    sw_g, plan_g = fv._plan_shard_verify_schedule(all_giant, n_workers=24)
    assert sw_g == 12 and all(p[4] == 2 for p in plan_g)

    # Single worker / single shard fallback stays exact.
    sw1, plan1 = fv._plan_shard_verify_schedule(fake_shards, n_workers=1)
    assert sw1 == 1 and all(p[4] == 1 for p in plan1)

    # 2. End-to-end multi-shard verify_target test: LPT submission order, giant inner_workers >= 2,
    #    1-worker vs multi-worker parity, and planted-fault RED control.
    root = tmp_path / "sharded_model"
    # Force multi-shard output with 2 small shards + 1 much larger tail shard.
    w = Writer(root, tmp_path / "sp", names=NAMES_01, shard_bytes=64 * 1024)
    torch.manual_seed(7)
    w.add(writer.ExactTensor("small_a", torch.randn(32, 64, dtype=torch.float32), role="other"))
    w.add(writer.ExactTensor("small_b", torch.randn(32, 64, dtype=torch.float32), role="other"))
    w.add(writer.ExactTensor("giant_tail", torch.randn(256, 512, dtype=torch.float32), role="table"))
    w.close(_meta_v2())

    shards = sorted(root.glob("*.safetensors"))
    assert len(shards) >= 2
    sizes = {p.stat().st_size for p in shards}
    giant_sz = max(sizes)
    assert giant_sz > min(sizes) * 4

    # Lower threshold for small unit-test files so the giant tail shard exercises inner_workers >= 2 live.
    orig_plan = fv._plan_shard_verify_schedule
    monkeypatch.setattr(
        fv,
        "_plan_shard_verify_schedule",
        lambda active, nw: orig_plan(active, nw, giant_shard_bytes=giant_sz),
    )

    seen_calls: list[tuple[int, int]] = []
    orig_hr = hash_scan.hash_ranges

    def _spy_hr(buf, parts, *, workers=1, window=64 << 20):
        seen_calls.append((len(buf), int(workers)))
        return orig_hr(buf, parts, workers=workers, window=window)

    monkeypatch.setattr(hash_scan, "hash_ranges", _spy_hr)
    rec_multi = fv.verify_target(root, require_folder_files=False, workers=4)
    assert rec_multi["ok"] is True
    assert any(sz == giant_sz and nw >= 2 for sz, nw in seen_calls), f"giant shard must run with workers>=2: {seen_calls}"

    # Verify exact parity against workers=1.
    rec_single = fv.verify_target(root, require_folder_files=False, workers=1)
    assert rec_multi["weights_sha256"] == rec_single["weights_sha256"]
    assert rec_multi["payloads_verified"] == rec_single["payloads_verified"] == 3

    # Planted-fault RED control: flip 1 byte in the giant shard -> must raise VerifyError.
    giant_path = max(shards, key=lambda p: p.stat().st_size)
    raw = bytearray(giant_path.read_bytes())
    raw[-17] ^= 0x01
    giant_path.write_bytes(bytes(raw))
    with pytest.raises(fv.VerifyError, match="SHA-256 mismatch"):
        fv.verify_target(root, require_folder_files=False, workers=4)
