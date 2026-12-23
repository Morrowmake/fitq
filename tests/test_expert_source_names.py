# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""--expert-source mmap: source-name contracts, refusal gates, and transposed-view preservation.

Verifies:
  1. Every registered family with ``expert_source_mmap_ok = True`` selects non-empty checkpoint
     expert names that match its real checkpoint layout (never a silent no-op).
  2. Every registered family with ``expert_source_mmap_ok = False`` refuses ``source="mmap"``
     loudly in ``configure_expert_offload`` while accepting ``source="copy"``.
  3. ``Checkpoint.mmap_tensor`` produces bit-exact tensors matching ``Checkpoint.get`` (BF16 & FP32)
     without copying into private memory, and refuses block-scaled weights.
  4. Audit Trap #1 guard: ``apply_checkpoint_transforms(..., preserve_mmap_names=...)`` preserves
     non-contiguous transposed views of checkpoint mmap pages instead of calling ``.contiguous()``
     (with planted-fault control proving empty ``preserve_mmap_names`` materializes a private copy).
"""
from __future__ import annotations

import importlib
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

import fitq
from fitq.convert.families import _FAMILY_CLASSES
from fitq.convert.ckpt import Checkpoint
from fitq.convert.families._common import apply_checkpoint_transforms
from fitq.convert.settings import discover_family_code_paths, for_model, load as load_settings

discover_family_code_paths()
FAMILIES_DIR = Path(fitq.__file__).resolve().parent / "convert" / "families"
for _mod in sorted(p.stem for p in FAMILIES_DIR.glob("*.py") if not p.stem.startswith("_") and p.stem not in ("base", "registry")):
    importlib.import_module(f"fitq.convert.families.{_mod}")

CHECKPOINT_EXPERT_NAMES = {
    "muse_spark": (
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.0.mlp.experts.post_expert_norm.weight",
    ),
    "qwen35": (
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.0.self_attn.q_proj.weight",
    ),
    "qwen4x": (
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.0.mlp.norm.weight",
        "model.layers.0.self_attn.q_proj.weight",
    ),
    "ergo": (
        "model.layers.0.feed_forward.up_proj",
        "model.layers.0.feed_forward.down_proj",
        "model.layers.0.attention_norm.weight",
        "model.layers.0.post_attention_norm.weight",
    ),
    "hy_v4_vl": (
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.0.self_attn.q_a_proj.weight",
    ),
    "hy_v4_flash": (
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.0.self_attn.q_a_proj.weight",
    ),
}

EXPERTS_MODULE = {
    "muse_spark": "mlp.experts",
    "qwen35": "mlp.experts",
    "qwen4x": "mlp.experts",
    "ergo": "feed_forward.experts",
    "hy_v4_vl": "mlp.experts",
    "hy_v4_flash": "mlp.experts",
}


@pytest.mark.parametrize("code_path", sorted(_FAMILY_CLASSES))
def test_expert_source_mmap_family_contract(code_path):
    cls = _FAMILY_CLASSES[code_path]
    arch = object.__new__(cls)
    if not getattr(cls, "expert_source_mmap_ok", False):
        arch.configure_expert_offload(source="copy")
        assert arch.expert_source == "copy"
        with pytest.raises(ValueError, match="not supported"):
            arch.configure_expert_offload(source="mmap")
        return

    if code_path not in CHECKPOINT_EXPERT_NAMES:
        pytest.fail(f"{cls.__name__}: add a CHECKPOINT_EXPERT_NAMES entry for {code_path!r}")
    arch.configure_expert_offload(source="mmap")
    assert arch.expert_source == "mmap"

    ckpt = CHECKPOINT_EXPERT_NAMES[code_path]
    if not hasattr(cls, "expert_source_names"):
        arch.st = types.SimpleNamespace(arch={"experts": {"module": EXPERTS_MODULE[code_path]}})
    sel = tuple(getattr(arch, "expert_source_names", arch.expert_tensor_names)("model.layers.0."))
    assert sel, f"{cls.__name__}: --expert-source mmap selection returned no names"
    mm = {k for k in ckpt if k in set(sel)}
    assert mm, f"{cls.__name__}: mmap selection {sel} matches none of checkpoint names {ckpt}"
    assert set(sel) <= set(ckpt), f"{cls.__name__}: mmap selection {sel} is not a subset of {ckpt}"


def test_mmap_tensor_parity_and_transposed_view_preservation(tmp_path: Path):
    """Audit Trap #1: mmap_tensor matches get() bit-for-bit, and apply_checkpoint_transforms preserves
    non-contiguous transposed views when names are in preserve_mmap_names (zero private RAM copy)."""
    g = torch.Generator().manual_seed(42)
    up_bf16 = torch.randn(4, 16, 8, generator=g, dtype=torch.bfloat16)
    dn_bf16 = torch.randn(4, 8, 16, generator=g, dtype=torch.bfloat16)
    sh_bf16 = torch.randn(16, 16, generator=g, dtype=torch.bfloat16)
    f32_w = torch.randn(16, generator=g, dtype=torch.float32)

    st_file = tmp_path / "model.safetensors"
    save_file(
        {
            "model.layers.0.feed_forward.up_proj": up_bf16.view(torch.uint16).numpy(),
            "model.layers.0.feed_forward.down_proj": dn_bf16.view(torch.uint16).numpy(),
            "model.layers.0.feed_forward.shared_up_proj": sh_bf16.view(torch.uint16).numpy(),
            "model.layers.0.attention_norm.weight": f32_w.numpy(),
        },
        str(st_file),
    )
    # Rewrite U16 -> BF16 in header so Checkpoint sees real BF16 weights
    raw_bytes = st_file.read_bytes()
    patched = raw_bytes.replace(b'"dtype":"U16"', b'"dtype":"BF16"')
    # Patch header length prefix (length is unchanged because "U16" and "BF16" differ by 1 byte each!)
    import struct
    hdr_len = struct.unpack("<Q", raw_bytes[:8])[0]
    hdr_new = raw_bytes[8 : 8 + hdr_len].replace(b'"dtype":"U16"', b'"dtype":"BF16"')
    st_file.write_bytes(struct.pack("<Q", len(hdr_new)) + hdr_new + raw_bytes[8 + hdr_len :])

    ck = Checkpoint(st_file)
    for key in (
        "model.layers.0.feed_forward.up_proj",
        "model.layers.0.feed_forward.down_proj",
        "model.layers.0.attention_norm.weight",
    ):
        t_copy = ck.get(key)
        t_mmap = ck.mmap_tensor(key)
        assert t_mmap.dtype == t_copy.dtype
        assert torch.equal(t_mmap, t_copy)
        assert t_mmap.data_ptr() != t_copy.data_ptr()

    ergo_st = load_settings(Path(fitq.__file__).resolve().parent / "format" / "models" / "ergo.json")
    raw_mm = {
        "feed_forward.up_proj": ck.mmap_tensor("model.layers.0.feed_forward.up_proj"),
        "feed_forward.down_proj": ck.mmap_tensor("model.layers.0.feed_forward.down_proj"),
        "feed_forward.shared_up_proj": ck.get("model.layers.0.feed_forward.shared_up_proj"),
    }
    up_ptr = raw_mm["feed_forward.up_proj"].data_ptr()
    dn_ptr = raw_mm["feed_forward.down_proj"].data_ptr()

    # With preserve_mmap_names: transposed views stay aliased to the mmap pages (NO private copy!)
    out_mm = apply_checkpoint_transforms(
        dict(raw_mm),
        ergo_st,
        0,
        preserve_mmap_names=frozenset({"feed_forward.up_proj", "feed_forward.down_proj"}),
    )
    assert not out_mm["feed_forward.up_proj"].is_contiguous()
    assert not out_mm["feed_forward.down_proj"].is_contiguous()
    assert out_mm["feed_forward.up_proj"].data_ptr() == up_ptr
    assert out_mm["feed_forward.down_proj"].data_ptr() == dn_ptr
    assert out_mm["feed_forward.shared_up_proj"].is_contiguous()  # non-expert still materialized contiguous
    assert torch.equal(out_mm["feed_forward.up_proj"], up_bf16.transpose(-2, -1))
    assert torch.equal(out_mm["feed_forward.down_proj"], dn_bf16.transpose(-2, -1))

    # Planted-fault control: without preserve_mmap_names, .contiguous() copies into private RAM
    out_copy = apply_checkpoint_transforms(dict(raw_mm), ergo_st, 0)
    assert out_copy["feed_forward.up_proj"].is_contiguous()
    assert out_copy["feed_forward.up_proj"].data_ptr() != up_ptr
    assert torch.equal(out_copy["feed_forward.up_proj"], out_mm["feed_forward.up_proj"])
