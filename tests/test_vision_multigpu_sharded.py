# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for multi-GPU sharded vision-tower pre-quantization (0-bit exact parity with serial)."""
from __future__ import annotations

from pathlib import Path
import threading
from types import SimpleNamespace

import torch

from fitq.convert.cli_args import vision_records
from fitq.convert.vision_cache import (
    PreQuantizedVisionIndex,
    collect_sharded_vision_names,
    prequantize_vision_sharded,
    work_vision_chunks,
)
from fitq.format.hadamard import DEFAULT_ROT_IN_MAX_20, Rotations


class _SimpleSharedStore:
    def __init__(self, root: Path):
        self.dir = root
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def claim(self, key: str) -> bool:
        p = self.dir / f"{key}.claim"
        try:
            fd = p.open("xb")
            fd.close()
            return True
        except FileExistsError:
            return False

    def before(self) -> None:
        pass

    def save(self, key: str, obj) -> None:
        tmp = self.dir / f".{key}.tmp"
        torch.save(obj, tmp)
        tmp.replace(self.dir / f"{key}.pt")

    def wait(self, key: str, keys: list[str], poll_sec: float = 0.05):
        import time

        for _ in range(200):
            if all((self.dir / f"{k}.pt").is_file() for k in keys):
                return [torch.load(self.dir / f"{k}.pt", map_location="cpu", weights_only=False) for k in keys]
            time.sleep(poll_sec)
        return None


def _fake_arch_and_st():
    torch.manual_seed(7)
    tensors = {
        f"model.visual.blocks.{i}.attn.qkv.weight": torch.randn(16, 16, dtype=torch.bfloat16)
        for i in range(6)
    }
    tensors["model.visual.blocks.0.attn.qkv.bias"] = torch.randn(32, dtype=torch.bfloat16)
    tensors["model.language_model.layers.0.self_attn.q_proj.weight"] = torch.randn(32, 32, dtype=torch.bfloat16)

    ck = SimpleNamespace(map=list(tensors.keys()), get=lambda k: tensors[k])
    arch = SimpleNamespace(ck=ck)

    def _classify(k: str):
        if k.startswith("model.visual."):
            return ("vision", "exact")
        return ("attn", "packed")

    st = SimpleNamespace(classify=_classify)
    return arch, st, tensors


def test_collect_sharded_vision_names_filters_mode_and_role() -> None:
    arch, st, _ = _fake_arch_and_st()
    assert len(collect_sharded_vision_names(arch, st, SimpleNamespace(vision="fq6"))) == 6
    assert collect_sharded_vision_names(arch, st, SimpleNamespace(vision="exact")) == []
    assert collect_sharded_vision_names(arch, st, SimpleNamespace(vision="omit")) == []
    assert collect_sharded_vision_names(arch, st, SimpleNamespace(vision="plain8")) == []


def test_sharded_vision_matches_serial_bit_for_bit_and_rejects_mismatched_sig(tmp_path: Path) -> None:
    arch, st, tensors = _fake_arch_and_st()
    a = SimpleNamespace(vision="fq2", seed=123, starts=1, device="cpu")
    sig = "sig_vision_test"
    parts_dir = tmp_path / "VISION.parts"
    cap_dir = tmp_path / "VISION.dshards"
    store = _SimpleSharedStore(parts_dir)
    logs: list[str] = []

    # Run lead + sibling worker thread concurrently over chunk_size=2 (3 chunks).
    worker_did = [False]

    def _worker():
        import time

        for _ in range(100):
            if (cap_dir / "manifest.json").is_file():
                worker_did[0] = work_vision_chunks(arch, a, store, cap_dir, sig, logs.append, dev="cpu")
                return
            time.sleep(0.01)

    t = threading.Thread(target=_worker)
    t.start()
    out_dir = prequantize_vision_sharded(
        arch, st, a, store, cap_dir, sig, logs.append, dev="cpu", chunk_size=2,
    )
    t.join()
    assert out_dir == parts_dir
    assert not cap_dir.exists()

    # Compare every vision tensor record against serial vision_records() bit-for-bit!
    idx = PreQuantizedVisionIndex(parts_dir, sig=sig, mode="fq2")
    rots_ref = Rotations(123, "cpu", DEFAULT_ROT_IN_MAX_20, None)
    for k in collect_sharded_vision_names(arch, st, a):
        got = idx.pop(k)
        ref = vision_records(k, tensors[k], "fq2", rots=rots_ref, starts=1)
        assert got is not None and len(got) == len(ref)
        for rg, rr in zip(got, ref, strict=True):
            assert type(rg) is type(rr)
            if hasattr(rg, "neg"):
                assert rg.key == rr.key and torch.equal(rg.neg, rr.neg)
            else:
                assert rg.name == rr.name
                assert torch.equal(rg.states, rr.states)
                assert torch.equal(rg.s_row, rr.s_row)
    idx.close()

    # Planted-fault control: wrong sig or wrong mode MUST refuse pre-encoded cache!
    bad_sig = PreQuantizedVisionIndex(parts_dir, sig="wrong_sig", mode="fq2")
    assert bad_sig.pop("model.visual.blocks.0.attn.qkv.weight") is None
    bad_mode = PreQuantizedVisionIndex(parts_dir, sig=sig, mode="fq6")
    assert bad_mode.pop("model.visual.blocks.0.attn.qkv.weight") is None
