# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for lazy 500 GB+ sharded HF checkpoint loading (bounded LRU shard handles + header-only inspection)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import mmap
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from fitq.budget.inspect_model import AutoMapError, inspect_model, read_safetensors_headers
from fitq.convert.ckpt import Checkpoint, read_header


def _build_many_shard_hf_checkpoint(
    root: Path,
    *,
    n_shards: int = 120,
    hidden: int = 32,
    inter: int = 64,
    vocab: int = 64,
) -> tuple[Path, dict[str, torch.Tensor]]:
    """Build a genuine sharded HF checkpoint spread across ``n_shards`` safetensors files + index JSON."""
    mdir = root / f"hf_{n_shards}_shards"
    mdir.mkdir(parents=True, exist_ok=True)
    n_layers = max(1, (n_shards - 2) // 4)
    cfg = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": hidden // 2,
        "vocab_size": vocab,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    g = torch.Generator().manual_seed(2026)
    all_tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn((vocab, hidden), generator=g, dtype=torch.float32).to(torch.bfloat16),
        "model.norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "lm_head.weight": torch.randn((vocab, hidden), generator=g, dtype=torch.float32).to(torch.bfloat16),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        all_tensors[f"{p}input_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
        all_tensors[f"{p}post_attention_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
        all_tensors[f"{p}self_attn.q_proj.weight"] = torch.randn((hidden, hidden), generator=g).to(torch.bfloat16)
        all_tensors[f"{p}self_attn.k_proj.weight"] = torch.randn((hidden, hidden), generator=g).to(torch.bfloat16)
        all_tensors[f"{p}self_attn.v_proj.weight"] = torch.randn((hidden, hidden), generator=g).to(torch.bfloat16)
        all_tensors[f"{p}self_attn.o_proj.weight"] = torch.randn((hidden, hidden), generator=g).to(torch.bfloat16)
        all_tensors[f"{p}mlp.gate_proj.weight"] = torch.randn((inter, hidden), generator=g).to(torch.bfloat16)
        all_tensors[f"{p}mlp.up_proj.weight"] = torch.randn((inter, hidden), generator=g).to(torch.bfloat16)
        all_tensors[f"{p}mlp.down_proj.weight"] = torch.randn((hidden, inter), generator=g).to(torch.bfloat16)

    keys = sorted(all_tensors.keys())
    assert len(keys) >= n_shards
    buckets: list[dict[str, torch.Tensor]] = [{} for _ in range(n_shards)]
    for idx, k in enumerate(keys):
        buckets[idx % n_shards][k] = all_tensors[k]

    weight_map: dict[str, str] = {}
    for si, shard_tensors in enumerate(buckets):
        fname = f"model-{si + 1:05d}-of-{n_shards:05d}.safetensors"
        save_file(shard_tensors, str(mdir / fname))
        for k in shard_tensors:
            weight_map[k] = fname

    (mdir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": sum(t.numel() * t.element_size() for t in all_tensors.values())},
                    "weight_map": weight_map}),
        encoding="utf-8",
    )
    return mdir, all_tensors


def test_checkpoint_lazy_120_shards_bounded_lru_and_zero_eager_mmap(tmp_path: Path, monkeypatch):
    """Opening & reading a 120-shard HF checkpoint never eagerly opens/mmaps all shards and keeps FDs/headers bounded."""
    mdir, expected = _build_many_shard_hf_checkpoint(tmp_path, n_shards=120)

    def _forbid_memmap(*_a, **_kw):
        raise AssertionError("Checkpoint.__init__/get/get_many must not eagerly create np.memmap handles")

    monkeypatch.setattr(np, "memmap", _forbid_memmap)

    with Checkpoint(mdir, max_open_shards=4, max_cached_headers=8) as ck:
        # 1. Startup opens ZERO shard FDs and reads ZERO shard headers (index JSON only)
        assert ck.open_shard_count == 0
        assert ck.peak_open_shards == 0
        assert ck.cached_header_count == 0
        assert len(ck.files()) == 120

        # 2. Sequential get() across ALL 120 shards stays strictly within bounded LRU limits
        for name, ref in expected.items():
            got = ck.get(name)
            assert got.dtype == ref.dtype
            assert got.shape == ref.shape
            assert torch.equal(got, ref), f"byte mismatch on {name}"
            assert ck.open_shard_count <= 4
            assert ck.cached_header_count <= 8
        assert ck.peak_open_shards <= 4

        # 3. Single get_many() spanning ALL 120 shards across a thread pool still bounds open FDs strictly!
        all_names = list(expected.keys())
        with ThreadPoolExecutor(max_workers=4) as pool:
            got_many = ck.get_many(all_names, pool)
        assert len(got_many) == len(all_names)
        for name, got in zip(all_names, got_many):
            assert torch.equal(got, expected[name]), f"get_many mismatch on {name}"
        assert ck.open_shard_count <= 4
        assert ck.peak_open_shards <= 4

        # 4. Explicit eviction releases all idle FDs immediately
        evicted = ck.evict_shards()
        assert evicted > 0
        assert ck.open_shard_count == 0

    # Context exit leaves zero open handles
    assert ck.open_shard_count == 0


def test_inspect_model_120_shards_header_only_zero_mmap(tmp_path: Path, monkeypatch):
    """inspect_model & read_safetensors_headers scan 120 shards header-only without any mmap calls."""
    mdir, expected = _build_many_shard_hf_checkpoint(tmp_path, n_shards=120)

    def _forbid_mmap(*_a, **_kw):
        raise AssertionError("header-only inspect_model must never mmap weight shards")

    monkeypatch.setattr(np, "memmap", _forbid_mmap)
    monkeypatch.setattr(mmap, "mmap", _forbid_mmap)

    hdrs = read_safetensors_headers(mdir)
    assert len(hdrs) == len(expected)
    info = inspect_model(mdir, fmt="2.0-dev")
    assert info["n_layers"] > 0
    assert len(info["units"]) > 0


def test_checkpoint_env_max_open_shards_and_truncated_header_red_control(tmp_path: Path, monkeypatch):
    """FITQ_CKPT_MAX_OPEN_SHARDS override works, and truncated shard headers fail loudly (RED control)."""
    mdir, expected = _build_many_shard_hf_checkpoint(tmp_path, n_shards=6)
    monkeypatch.setenv("FITQ_CKPT_MAX_OPEN_SHARDS", "2")
    with Checkpoint(mdir) as ck:
        assert ck.max_open_shards == 2
        for name in expected:
            _ = ck.get(name)
        assert ck.peak_open_shards <= 2

    # Planted fault RED: truncated safetensors header refuses loudly in both read_header and read_safetensors_headers
    bad_dir = tmp_path / "bad_trunc"
    bad_dir.mkdir()
    bad_shard = bad_dir / "model.safetensors"
    bad_shard.write_bytes(struct.pack("<Q", 4096) + b'{"partial": ')
    with pytest.raises(ValueError, match="truncated safetensors header"):
        read_header(bad_shard)
    with pytest.raises(AutoMapError, match="truncated safetensors header"):
        read_safetensors_headers(bad_dir)


@pytest.mark.parametrize("load,error", [(Checkpoint, ValueError), (read_safetensors_headers, AutoMapError)])
def test_duplicate_tensor_in_unindexed_shards_is_ambiguous(tmp_path: Path, load, error):
    key = "model.norm.weight"
    first = tmp_path / "model.safetensors"
    second = tmp_path / "stale.safetensors"
    save_file({key: torch.ones(8)}, str(first))
    save_file({key: torch.zeros(4)}, str(second))

    with pytest.raises(error, match="duplicate tensor") as exc:
        load(tmp_path)
    for detail in (key, first.name, second.name):
        assert detail in str(exc.value)


def test_disjoint_shards_and_explicit_tensor_selection(tmp_path: Path):
    key, other = "model.norm.weight", "lm_head.weight"
    first, second = tmp_path / "model.safetensors", tmp_path / "other.safetensors"
    weights = torch.ones(8)
    save_file({key: weights}, str(first))
    save_file({other: torch.zeros(4)}, str(second))
    assert set(read_safetensors_headers(tmp_path)) == {key, other}
    with Checkpoint(tmp_path) as ck:
        assert torch.equal(ck.get(key), weights)
        assert torch.equal(ck.get(other), torch.zeros(4))

    # A leftover shard has no effect when the caller selects a file or provides an index.
    save_file({key: torch.zeros(4)}, str(second))
    with Checkpoint(second) as ck:
        assert torch.equal(ck.get(key), torch.zeros(4))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {key: first.name}}))
    assert read_safetensors_headers(tmp_path)[key]["shape"] == [8]
    with Checkpoint(tmp_path) as ck:
        assert ck.cached_header_count == ck.open_shard_count == 0
        assert torch.equal(ck.get(key), weights)
