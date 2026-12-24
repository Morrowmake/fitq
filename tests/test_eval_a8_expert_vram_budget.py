# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for BF16 A8 evaluation routed-expert VRAM budgeting and defensive pre-A8 offload."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from fitq.convert.families._common import DEFAULT_OFFLOAD_HEADROOM_BYTES
from fitq.convert.families.base import FamilyAdapter
from fitq.convert.shared_experts import SharedExpertStore
from fitq.eval_weights import (
    _apply_hx_layer,
    _maybe_offload_experts_before_a8_lo,
    configure_eval_offload_budget,
    restore_eval_offload_budget,
)
from fitq.format.container import HxFile
from fitq.format.header import NAMES_01
from fitq.format.records import Plain8Tensor, SignVector
from tests.test_fitq2_safetensors import Writer, _meta_v2


class _BudgetProbeArch:
    """Minimal adapter exercising ``FamilyAdapter._plan_layer_offload`` without loading weights."""

    moe = True
    offload_experts = "auto"
    offload_expert_chunk = None
    offload_tap_chunk = None
    expert_taps_alloc = False
    expert_vram_mult = 1.0
    offload_vram_headroom_bytes = DEFAULT_OFFLOAD_HEADROOM_BYTES
    offload_chunk_budget_bytes = 4 << 30
    offload_phase = "full"

    def __init__(self, *, free_vram_bytes: int, dtype: torch.dtype = torch.bfloat16):
        self.dev = "cpu"
        self.dtype = dtype
        self._offload_free_vram_override = int(free_vram_bytes)
        self.st = SimpleNamespace(arch={"experts": {"module": "mlp.experts"}})
        self.logs: list[str] = []
        self.offload_log = self.logs.append

    _current_offload_phase = FamilyAdapter._current_offload_phase
    _free_vram_bytes = FamilyAdapter._free_vram_bytes
    _plan_layer_offload = FamilyAdapter._plan_layer_offload


def _fake_moe_raw(E: int, D: int, I: int, *, dense_elems: int) -> dict[str, SimpleNamespace]:
    return {
        "mlp.experts.gate_up_proj": SimpleNamespace(shape=(E, 2 * I, D)),
        "mlp.experts.down_proj": SimpleNamespace(shape=(E, D, I)),
        "self_attn.q_proj.weight": SimpleNamespace(shape=(dense_elems,)),
    }


def test_plan_layer_offload_a8_expert_vram_mult_across_gpu_tiers():
    gib = 1 << 30
    # Giant MoE (25.3125 GiB BF16 experts + ~1.5 GiB dense): 384 experts, D=7680, I=1536.
    giant_raw = _fake_moe_raw(E=384, D=7680, I=1536, dense_elems=(3 * gib) // 4)
    # Mid-size MoE (~1.5 GiB BF16 experts + ~0.2 GiB dense): 256 experts, D=2048, I=512.
    mid_raw = _fake_moe_raw(E=256, D=2048, I=512, dense_elems=(200 << 20) // 2)

    # 1. 64 GiB GPU (53 GiB free after pinned hidden states) + A8 BF16 + 10k long ctx -> MUST offload.
    arch64 = _BudgetProbeArch(free_vram_bytes=53 * gib)
    saved = configure_eval_offload_budget(
        arch64, activation="a8", dt=torch.bfloat16, dev=torch.device("cpu"),
        max_seq_len=10761, total_vram_override=64 * gib,
    )
    assert arch64.expert_vram_mult == 2.0
    assert arch64.offload_vram_headroom_bytes >= 13 * gib
    names, chunk = arch64._plan_layer_offload(giant_raw, "layer 2")
    assert len(names) == 2 and chunk is not None and chunk >= 16
    assert any("x2.0" in m for m in arch64.logs), f"expected 2.0x diagnostic in offload log: {arch64.logs}"

    # Also offloads on 64 GiB GPU even with full 63.4 GiB free (no pinned hidden states) at 4K or 16K.
    arch64_full = _BudgetProbeArch(free_vram_bytes=int(63.4 * gib))
    configure_eval_offload_budget(
        arch64_full, activation="a8", dt=torch.bfloat16, dev=torch.device("cpu"),
        max_seq_len=4096, total_vram_override=64 * gib,
    )
    names_f, chunk_f = arch64_full._plan_layer_offload(giant_raw, "layer 2")
    assert len(names_f) == 2 and chunk_f is not None

    # Restore cleanly resets attributes to pre-eval defaults.
    restore_eval_offload_budget(arch64, saved)
    assert arch64.expert_vram_mult == 1.0
    assert arch64.offload_vram_headroom_bytes == DEFAULT_OFFLOAD_HEADROOM_BYTES

    # 2. Control: A16 BF16 on 63.4 GiB free (1x experts = 25.3 GiB) stays GPU-resident.
    arch64_a16 = _BudgetProbeArch(free_vram_bytes=int(63.4 * gib))
    configure_eval_offload_budget(
        arch64_a16, activation="a16", dt=torch.bfloat16, dev=torch.device("cpu"),
        max_seq_len=10761, total_vram_override=64 * gib,
    )
    assert arch64_a16.expert_vram_mult == 1.0
    names_a16, chunk_a16 = arch64_a16._plan_layer_offload(giant_raw, "layer 2")
    assert names_a16 == set() and chunk_a16 is None

    # 3. 80 GiB & 96 GiB GPUs (70 / 85 GiB free after pinned h) stay GPU-resident for giant MoE A8 BF16.
    for total_g, free_g in ((80, 70), (96, 85)):
        arch_hi = _BudgetProbeArch(free_vram_bytes=free_g * gib)
        configure_eval_offload_budget(
            arch_hi, activation="a8", dt=torch.bfloat16, dev=torch.device("cpu"),
            max_seq_len=16384, total_vram_override=total_g * gib,
        )
        names_hi, chunk_hi = arch_hi._plan_layer_offload(giant_raw, "layer 2")
        assert names_hi == set() and chunk_hi is None, f"{total_g} GiB GPU should keep giant MoE GPU-resident"

    # 4. Mid-size MoE (1.5 GiB experts -> 3.0 GiB A8) stays GPU-resident on 16 GiB & 24 GiB GPUs.
    for total_g, free_g in ((16, 15), (24, 22)):
        arch_mid = _BudgetProbeArch(free_vram_bytes=free_g * gib)
        configure_eval_offload_budget(
            arch_mid, activation="a8", dt=torch.bfloat16, dev=torch.device("cpu"),
            max_seq_len=16384, total_vram_override=total_g * gib,
        )
        names_m, chunk_m = arch_mid._plan_layer_offload(mid_raw, "layer 0")
        assert names_m == set() and chunk_m is None, f"{total_g} GiB GPU should keep mid MoE GPU-resident"


class _TinyExperts(nn.Module):
    def __init__(self, E: int, D: int, I: int):
        super().__init__()
        self.num_experts = E
        self.gate_up_proj = nn.Parameter(torch.zeros(E, 2 * I, D, dtype=torch.bfloat16), requires_grad=False)
        self.down_proj = nn.Parameter(torch.zeros(E, D, I, dtype=torch.bfloat16), requires_grad=False)
        self._offload_experts = False


class _TinyLayer(nn.Module):
    def __init__(self, E: int, D: int, I: int):
        super().__init__()
        self.experts = _TinyExperts(E, D, I)


class _TinyArch:
    moe = True
    offload_experts = "auto"
    offload_vram_headroom_bytes = DEFAULT_OFFLOAD_HEADROOM_BYTES
    offload_chunk_budget_bytes = 4 << 30
    dev = "cpu"
    dtype = torch.bfloat16

    def __init__(self, free_vram_bytes: int, shared_expert_store=None):
        self._free = int(free_vram_bytes)
        self.shared_expert_store = shared_expert_store
        self.logs: list[str] = []
        self.offload_log = self.logs.append

    def _free_vram_bytes(self) -> int:
        return self._free

    def experts(self, layer: _TinyLayer) -> _TinyExperts:
        return layer.experts


def _write_tiny_a8_expert_ckpt(root: Path, sp: Path, E: int, D: int, I: int) -> None:
    torch.manual_seed(11)
    w = Writer(root, sp, names=NAMES_01)
    w.add(SignVector(key="L0.in.gu", neg=torch.zeros(D, dtype=torch.bool), block=16))
    w.add(SignVector(key="L0.in.dn", neg=torch.zeros(I, dtype=torch.bool), block=16))
    for e in range(E):
        w.add(Plain8Tensor(
            name=f"model.language_model.layers.0.mlp.experts.{e}.gate_up",
            layer=0,
            shape=(2 * I, D),
            u8=torch.randint(1, 255, (2 * I, D), dtype=torch.uint8),
            s_row=torch.linspace(0.02, 0.14, 2 * I, dtype=torch.float32),
            sign_in="L0.in.gu",
            rot_in=16,
            out_neg=None,
            rot_out=1,
            role="experts",
        ))
        w.add(Plain8Tensor(
            name=f"model.language_model.layers.0.mlp.experts.{e}.down",
            layer=0,
            shape=(D, I),
            u8=torch.randint(1, 255, (D, I), dtype=torch.uint8),
            s_row=torch.linspace(0.02, 0.14, D, dtype=torch.float32),
            sign_in="L0.in.dn",
            rot_in=16,
            out_neg=None,
            rot_out=1,
            role="experts",
        ))
    w.close(_meta_v2())


def test_defensive_pre_a8_lo_migration_and_shared_store_routing(tmp_path, monkeypatch):
    import fitq.eval_weights as ew

    gib = 1 << 30
    E, D, I = 4, 32, 16
    ckpt_dir = tmp_path / "ckpt"
    _write_tiny_a8_expert_ckpt(ckpt_dir, tmp_path / "sp", E, D, I)

    # 1. Direct helper checks: tight VRAM migrates; ample VRAM or offload="never" does not.
    layer_tight = _TinyLayer(E, D, I)
    arch_tight = _TinyArch(free_vram_bytes=20 * gib)
    monkeypatch.setattr(ew, "_a8_lo_extra_vram_bytes", lambda *_a, **_k: 25 * gib)
    migrated = _maybe_offload_experts_before_a8_lo(
        arch_tight, layer_tight.experts, 0,
        layer_tight.experts.gate_up_proj, layer_tight.experts.down_proj,
        tuple(layer_tight.experts.gate_up_proj.shape), torch.bfloat16,
        tuple(layer_tight.experts.down_proj.shape), torch.bfloat16,
        num_quant_experts=E, want_gu_lo=True, want_dn_lo=True,
    )
    assert migrated is True
    assert layer_tight.experts._offload_experts is True
    assert any("pre-a8" in m for m in arch_tight.logs)

    layer_ample = _TinyLayer(E, D, I)
    arch_ample = _TinyArch(free_vram_bytes=50 * gib)
    assert _maybe_offload_experts_before_a8_lo(
        arch_ample, layer_ample.experts, 0,
        layer_ample.experts.gate_up_proj, layer_ample.experts.down_proj,
        tuple(layer_ample.experts.gate_up_proj.shape), torch.bfloat16,
        tuple(layer_ample.experts.down_proj.shape), torch.bfloat16,
        num_quant_experts=E, want_gu_lo=True, want_dn_lo=True,
    ) is False
    assert layer_ample.experts._offload_experts is False

    layer_never = _TinyLayer(E, D, I)
    arch_never = _TinyArch(free_vram_bytes=20 * gib)
    arch_never.offload_experts = "never"
    assert _maybe_offload_experts_before_a8_lo(
        arch_never, layer_never.experts, 0,
        layer_never.experts.gate_up_proj, layer_never.experts.down_proj,
        tuple(layer_never.experts.gate_up_proj.shape), torch.bfloat16,
        tuple(layer_never.experts.down_proj.shape), torch.bfloat16,
        num_quant_experts=E, want_gu_lo=True, want_dn_lo=True,
    ) is False

    # 2. End-to-end _apply_hx_layer with defensive migration (both standalone CPU & SharedExpertStore).
    with HxFile(ckpt_dir, device="cpu") as hx:
        # Standalone CPU offload path (no SharedExpertStore).
        layer_solo = _TinyLayer(E, D, I)
        arch_solo = _TinyArch(free_vram_bytes=20 * gib)
        applied, a8_bound = _apply_hx_layer(arch_solo, layer_solo, 0, hx, {}, activation="a8")
        assert applied == 2 * E and a8_bound == 2 * E
        assert layer_solo.experts._offload_experts is True
        assert tuple(layer_solo.experts.gate_up_proj.shape) == (E, 2 * I, D)
        assert tuple(layer_solo.experts.down_proj.shape) == (E, D, I)
        assert getattr(layer_solo.experts, "_fitq_gu_lo", None) is not None
        assert getattr(layer_solo.experts, "_fitq_dn_lo", None) is not None
        assert layer_solo.experts.gate_up_proj.abs().sum().item() > 0.0

        # SharedExpertStore path: defensive migration seamlessly routes hi+lo into shared read-only mmap!
        shx = SharedExpertStore(tmp_path / "shx", max_blobs=2)
        try:
            layer_shx = _TinyLayer(E, D, I)
            arch_shx = _TinyArch(free_vram_bytes=20 * gib, shared_expert_store=shx)
            applied_s, a8_s = _apply_hx_layer(arch_shx, layer_shx, 0, hx, {}, activation="a8")
            assert applied_s == 2 * E and a8_s == 2 * E
            assert layer_shx.experts._offload_experts is True
            assert getattr(layer_shx.experts.gate_up_proj, "_fitq_shared_expert", False) is True
            assert getattr(layer_shx.experts.gate_up_proj, "_fitq_ro_mmap", False) is True
            assert torch.equal(layer_shx.experts.gate_up_proj, layer_solo.experts.gate_up_proj)
            assert torch.equal(layer_shx.experts.down_proj, layer_solo.experts.down_proj)
            assert torch.equal(layer_shx.experts._fitq_gu_lo, layer_solo.experts._fitq_gu_lo)
            assert torch.equal(layer_shx.experts._fitq_dn_lo, layer_solo.experts._fitq_dn_lo)
        finally:
            shx.cleanup()


def test_striped_shared_q_eval_parity(tmp_path):
    """N-GPU striped quantized expert build in SharedExpertStore matches 1-GPU build bit-for-bit."""
    from concurrent.futures import ThreadPoolExecutor

    E, D, I = 7, 32, 16  # Non-divisible by 4 to exercise uneven stripe boundaries.
    ckpt_dir = tmp_path / "ckpt_striped"
    _write_tiny_a8_expert_ckpt(ckpt_dir, tmp_path / "sp_striped", E, D, I)

    # 1. Single-rank baseline via SharedExpertStore.get_or_create.
    shx_ref = SharedExpertStore(tmp_path / "shx_ref", max_blobs=2)
    try:
        with HxFile(ckpt_dir, device="cpu") as hx_ref:
            layer_ref = _TinyLayer(E, D, I)
            arch_ref = _TinyArch(free_vram_bytes=64 << 30, shared_expert_store=shx_ref)
            applied_ref, a8_ref = _apply_hx_layer(arch_ref, layer_ref, 0, hx_ref, {}, activation="a8")
            assert applied_ref == 2 * E and a8_ref == 2 * E
            ref_gu = layer_ref.experts.gate_up_proj.clone()
            ref_dn = layer_ref.experts.down_proj.clone()
            ref_gu_lo = layer_ref.experts._fitq_gu_lo.clone()
            ref_dn_lo = layer_ref.experts._fitq_dn_lo.clone()
    finally:
        shx_ref.cleanup()

    # 2. 4-rank cooperative striped build via SharedExpertStore.get_or_create_striped.
    shx_root = tmp_path / "shx_striped"
    sh_num = 4

    def _run_rank(sh_idx: int) -> tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        store = SharedExpertStore(shx_root, max_blobs=2)
        with HxFile(ckpt_dir, device="cpu") as hx_r:
            layer_r = _TinyLayer(E, D, I)
            arch_r = _TinyArch(free_vram_bytes=64 << 30, shared_expert_store=store)
            arch_r.shared_expert_shard = (sh_idx, sh_num)
            ap, a8 = _apply_hx_layer(arch_r, layer_r, 0, hx_r, {}, activation="a8")
            assert getattr(layer_r.experts.gate_up_proj, "_fitq_shared_expert", False) is True
            assert getattr(layer_r.experts.gate_up_proj, "_fitq_ro_mmap", False) is True
            return (
                ap, a8,
                layer_r.experts.gate_up_proj.clone(),
                layer_r.experts.down_proj.clone(),
                layer_r.experts._fitq_gu_lo.clone(),
                layer_r.experts._fitq_dn_lo.clone(),
            )

    try:
        with ThreadPoolExecutor(max_workers=sh_num) as pool:
            outs = list(pool.map(_run_rank, range(sh_num)))
        for sh_idx, (ap, a8, gu, dn, gu_lo, dn_lo) in enumerate(outs):
            assert ap == 2 * E and a8 == 2 * E, f"rank {sh_idx} applied mismatch"
            assert torch.equal(gu, ref_gu), f"rank {sh_idx} gate_up_proj bit mismatch"
            assert torch.equal(dn, ref_dn), f"rank {sh_idx} down_proj bit mismatch"
            assert torch.equal(gu_lo, ref_gu_lo), f"rank {sh_idx} gu_lo bit mismatch"
            assert torch.equal(dn_lo, ref_dn_lo), f"rank {sh_idx} dn_lo bit mismatch"
    finally:
        SharedExpertStore(shx_root, max_blobs=2).cleanup()


@pytest.mark.parametrize("lazy", [False, True])
def test_striped_materialize_mxfp4_experts_parity(tmp_path, lazy):
    """N-GPU striped materialize_mxfp4_experts matches 1-GPU unpack bit-for-bit (lazy and eager)."""
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from fitq.convert.families._common import materialize_mxfp4_experts
    from fitq.convert.shared_experts import attach_peer_shared_experts

    E, D, I = 7, 32, 16
    rng = np.random.default_rng(42)

    class _FakeBlockSource:
        def __init__(self, arr: np.ndarray, sc: np.ndarray):
            self._arr, self._sc = arr, sc

        def raw_bytes(self):
            return self._arr, self._sc, None

    def _mk_mx(proj_shapes: dict[str, tuple[int, int]]):
        mx = {}
        for k, (r, c) in proj_shapes.items():
            items = []
            for _ in range(E):
                d = rng.standard_normal((r, c)).astype(np.float32)
                s = np.ones((r, 1), dtype=np.float32)
                items.append(_FakeBlockSource(d, s) if lazy else (d, s))
            mx[k] = items
        return mx

    mx_exp = _mk_mx({"w1": (I, D), "w3": (I, D), "w2": (D, I)})

    def _dequant_batch(ds: list[np.ndarray], ss: list[np.ndarray]) -> torch.Tensor:
        out = [torch.from_numpy(d * s).to(torch.bfloat16) for d, s in zip(ds, ss)]
        return torch.stack(out, dim=0)

    class _MxLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.ffn = nn.Module()
            self.ffn.experts = _TinyExperts(E, D, I)

    offload_names = {"ffn.experts.gate_up_proj", "ffn.experts.down_proj"}
    # 1. Single-rank baseline
    shx_ref = SharedExpertStore(tmp_path / f"shx_mx_ref_{lazy}", max_blobs=2)
    try:
        mod_ref = _MxLayer()
        materialize_mxfp4_experts(
            mx_exp, mod_ref, offload_names, torch.device("cpu"), torch.bfloat16, _dequant_batch,
            "layer 0", inter_dim=I, hidden_dim=D, chunk_size=2,
            shared_store=shx_ref, layer_tag="L000", lazy=lazy,
        )
        ref_gu = mod_ref.ffn.experts.gate_up_proj.clone()
        ref_dn = mod_ref.ffn.experts.down_proj.clone()
    finally:
        shx_ref.cleanup()

    # 2. 4-rank cooperative striped unpack
    shx_root = tmp_path / f"shx_mx_striped_{lazy}"
    sh_num = 4

    def _run_rank(sh_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        store = SharedExpertStore(shx_root, max_blobs=2)
        mod_r = _MxLayer()
        materialize_mxfp4_experts(
            mx_exp, mod_r, offload_names, torch.device("cpu"), torch.bfloat16, _dequant_batch,
            "layer 0", inter_dim=I, hidden_dim=D, chunk_size=2,
            shared_store=store, shared_shard=(sh_idx, sh_num), layer_tag="L000", lazy=lazy,
        )
        return mod_r.ffn.experts.gate_up_proj.clone(), mod_r.ffn.experts.down_proj.clone()

    try:
        with ThreadPoolExecutor(max_workers=sh_num) as pool:
            outs = list(pool.map(_run_rank, range(sh_num)))
        for sh_idx, (gu, dn) in enumerate(outs):
            assert torch.equal(gu, ref_gu), f"rank {sh_idx} lazy={lazy} gate_up bit mismatch"
            assert torch.equal(dn, ref_dn), f"rank {sh_idx} lazy={lazy} down bit mismatch"
    finally:
        SharedExpertStore(shx_root, max_blobs=2).cleanup()

    # 3. attach_peer_shared_experts records shard tuple when sh_num > 1.
    class _AttachArch:
        moe = True
        path = tmp_path / "m"
        dtype = torch.bfloat16
        shared_expert_store = None

        def configure_shared_experts(self, st):
            self.shared_expert_store = st

    a_multi = _AttachArch()
    st_m = attach_peer_shared_experts(
        a_multi, tmp_path / "attach_m", est_layer_bytes=1 << 20, shard=(2, 4), log=lambda _m: None,
    )
    try:
        assert st_m is not None and a_multi.shared_expert_shard == (2, 4)
    finally:
        if st_m is not None:
            st_m.cleanup()
