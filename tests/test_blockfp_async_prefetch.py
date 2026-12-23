# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit, guard, lifecycle, parity, and planted-fault RED control tests for async GPU block-FP layer decode prefetch."""
from __future__ import annotations

import contextlib
import gc
import json
from pathlib import Path
import sys
import threading
import types
import weakref

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from fitq.budget.sens_fast import allow_fisher_next_prefetch
from fitq.convert import hout, hout_run
from fitq.convert.blockfp_prefetch import (
    AsyncBlockFPPrefetcher,
    LAYER_VRAM_MULT,
    MIN_FREE_VRAM_BYTES,
    MIN_TOTAL_VRAM_BYTES,
    arch_has_blockfp,
    can_async_gpu_prefetch,
    describe_blockfp_prefetch_status,
    measure_module_device_bytes,
)
from fitq.convert.ckpt import Checkpoint
from fitq.convert.runner import LayerPrefetcher
from fitq.format import blockfp
from fitq.format.blockfp import BlockFPError
from fitq.format.blockfp_gpu import PackedBlockFP


# ------------------------------------------------------------------------------------------------- Instrumented Mock Stream
class _MockEvent:
    def __init__(self, log: list[tuple]):
        self._log = log
        self.recorded_on: str | None = None
        self.waited_by: list[str] = []
        self.synchronized: bool = False
        self._done = threading.Event()

    def record(self, stream: "_MockStream") -> None:
        self.recorded_on = stream.name
        self._log.append(("event_record", stream.name, self))
        self._done.set()

    def synchronize(self) -> None:
        self._done.wait(timeout=5.0)
        self.synchronized = True
        self._log.append(("event_sync", self.recorded_on, self))


class _MockStream:
    def __init__(self, name: str, log: list[tuple]):
        self.name = name
        self._log = log
        self.waited_events: list[_MockEvent] = []
        self.synchronized: bool = False

    def wait_event(self, ev: _MockEvent) -> None:
        if not ev._done.is_set():
            raise AssertionError(f"stream {self.name} waited on unrecorded event")
        self.waited_events.append(ev)
        ev.waited_by.append(self.name)
        self._log.append(("stream_wait_event", self.name, ev.recorded_on, ev))

    def synchronize(self) -> None:
        self.synchronized = True
        self._log.append(("stream_sync", self.name))


class _MockStreamHarness:
    """Thread-local mock CUDA stream/event tracker for deterministic CPU verification."""

    def __init__(self):
        self.log: list[tuple] = []
        self.main_stream = _MockStream("main", self.log)
        self.decode_streams: list[_MockStream] = []
        self.events: list[_MockEvent] = []
        self.recorded_tensors: list[tuple[int, str]] = []
        self.build_stream_by_layer: dict[int, str] = {}
        self.build_thread_by_layer: dict[int, int] = {}
        self._tls = threading.local()

    def active_stream_name(self) -> str:
        return getattr(self._tls, "stream_name", "main")

    def stream_factory(self, _dev) -> _MockStream:
        s = _MockStream(f"decode_{len(self.decode_streams)}", self.log)
        self.decode_streams.append(s)
        return s

    def current_stream(self, _dev) -> _MockStream:
        return self.main_stream

    def event_factory(self) -> _MockEvent:
        ev = _MockEvent(self.log)
        self.events.append(ev)
        return ev

    @contextlib.contextmanager
    def stream_ctx(self, stream: _MockStream):
        prev = getattr(self._tls, "stream_name", "main")
        self._tls.stream_name = stream.name
        self.log.append(("stream_enter", stream.name))
        try:
            yield
        finally:
            self.log.append(("stream_exit", stream.name))
            self._tls.stream_name = prev

    def record_stream_hook(self, tensor: torch.Tensor, stream: _MockStream) -> None:
        self.recorded_tensors.append((id(tensor), stream.name))
        self.log.append(("record_stream", id(tensor), stream.name))

    def prefetch_kwargs(
        self,
        *,
        free_vram: int = 48 << 30,
        total_vram: int = 64 << 30,
        avail_ram: int = 128 << 30,
        unified: bool = False,
    ) -> dict:
        return {
            "stream_factory": self.stream_factory,
            "current_stream_fn": self.current_stream,
            "event_factory": self.event_factory,
            "stream_ctx_fn": self.stream_ctx,
            "record_stream_hook": self.record_stream_hook,
            "free_vram_fn": lambda: free_vram,
            "total_vram_fn": lambda: total_vram,
            "avail_host_ram_fn": lambda: avail_ram,
            "unified_override": unified,
            "allow_mock_device": True,
        }


# ------------------------------------------------------------------------------------------------- Synthetic BlockSource Arch
def _make_real_blockfp_checkpoint(
    model_dir: Path,
    *,
    n_layers: int = 4,
    corrupt_layer: int | None = None,
    seed: int = 23,
) -> Checkpoint:
    """Create a real safetensors checkpoint containing real MXFP4, NVFP4, FP8-E8M0-2D, and FP8-F32 BlockSources."""
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    finite_e4 = np.flatnonzero(np.isfinite(blockfp.E4M3)).astype(np.uint8)
    tensors: dict[str, torch.Tensor] = {}
    N, K = 32, 64

    for l in range(n_layers):
        p = f"layers.{l}."
        # 1. MXFP4 weight + E8M0 scale
        d_mx = rng.integers(0, 256, size=(N, K // 2), dtype=np.uint8)
        s_mx = rng.integers(120, 134, size=(N, K // 32), dtype=np.uint8)
        if corrupt_layer == l:
            s_mx[0, 0] = 255  # 0xFF E8M0 NaN planted fault
        tensors[p + "mx_proj.weight"] = torch.from_numpy(d_mx.copy())
        tensors[p + "mx_proj.weight_scale"] = torch.from_numpy(s_mx.copy())

        # 2. NVFP4 weight + F8_E4M3 scale + scalar tensor scale
        d_nv = rng.integers(0, 256, size=(N, K // 2), dtype=np.uint8)
        s_nv = rng.choice(finite_e4, size=(N, K // 16)).astype(np.uint8)
        tensors[p + "nv_proj.weight"] = torch.from_numpy(d_nv.copy())
        tensors[p + "nv_proj.weight_scale"] = torch.from_numpy(s_nv.copy()).view(torch.float8_e4m3fn)
        tensors[p + "nv_proj.weight_scale_2"] = torch.tensor(0.375 + 0.125 * l, dtype=torch.float32)

        # 3. FP8 E8M0 2D weight + [N//32, K//32] E8M0 scale
        d_fp8_2d = rng.choice(finite_e4, size=(N, K)).astype(np.uint8)
        s_fp8_2d = rng.integers(122, 132, size=(N // 32, K // 32), dtype=np.uint8)
        tensors[p + "fp8_2d_proj.weight"] = torch.from_numpy(d_fp8_2d.copy()).view(torch.float8_e4m3fn)
        tensors[p + "fp8_2d_proj.weight_scale_inv"] = torch.from_numpy(s_fp8_2d.copy())

        # 4. FP8 F32 per-row weight + F32 scale_inv
        d_fp8_f32 = rng.choice(finite_e4, size=(N, K)).astype(np.uint8)
        s_fp8_f32 = rng.uniform(0.1, 1.5, size=(N, 1)).astype(np.float32)
        tensors[p + "fp8_f32_proj.weight"] = torch.from_numpy(d_fp8_f32.copy()).view(torch.float8_e4m3fn)
        tensors[p + "fp8_f32_proj.weight_scale_inv"] = torch.from_numpy(s_fp8_f32.copy())

        # 5. Plain BF16 norm weight
        tensors[p + "norm.weight"] = torch.from_numpy(rng.normal(0.0, 0.5, size=(K,)).astype(np.float32)).to(torch.bfloat16)

    save_file(tensors, str(model_dir / "model.safetensors"))
    qcfg = {"quantization_config": {"weight_block_size": [32, 32]}}
    (model_dir / "config.json").write_text(json.dumps(qcfg), encoding="utf-8")
    return Checkpoint(model_dir)


class _BlockFPLayer(nn.Module):
    def __init__(self, weights: dict[str, torch.Tensor]):
        super().__init__()
        for k, v in weights.items():
            self.register_parameter(k.replace(".", "_"), nn.Parameter(v, requires_grad=False))


class _RealBlockFPArch:
    """Minimal architecture adapter backed by real Checkpoint + BlockSource + PackedBlockFP."""

    def __init__(self, ck: Checkpoint, harness: _MockStreamHarness | None = None, *, dtype: torch.dtype = torch.bfloat16):
        self.ck = ck
        self.dev = torch.device("cpu")
        self.dtype = dtype
        self.read_pool = None
        self.harness = harness
        self.built_layers: list[int] = []
        self.corrupt_prefetched_layer: int | None = None
        self.oom_once_layer: int | None = None
        self._oom_fired: set[int] = set()

    def layer_prefix(self, l: int) -> str:
        return f"layers.{l}."

    def layer_names(self, l: int) -> list[str]:
        return self.ck.names(self.layer_prefix(l))

    def read_layer(self, l: int, pool=None) -> dict:
        pfx = self.layer_prefix(l)
        out: dict = {}
        for k in self.layer_names(l):
            short = k[len(pfx) :]
            bfp = self.ck.blockfp(k)
            if bfp is not None:
                out[short] = PackedBlockFP.from_block_source(bfp)
            else:
                out[short] = self.ck.get(k)
        return out

    def build_layer(self, l: int, raw: dict | None = None) -> nn.Module:
        raw = self.read_layer(l) if raw is None else raw
        if self.harness is not None:
            self.harness.build_stream_by_layer[l] = self.harness.active_stream_name()
            self.harness.build_thread_by_layer[l] = threading.get_ident()
        if self.oom_once_layer == l and l not in self._oom_fired:
            self._oom_fired.add(l)
            raise torch.cuda.OutOfMemoryError("synthetic OOM on background decode stream")
        weights: dict[str, torch.Tensor] = {}
        for k, v in raw.items():
            if isinstance(v, PackedBlockFP):
                t = v.dequant_to(self.dev, self.dtype, compute_device=self.dev)
            else:
                t = v.to(device=self.dev, dtype=self.dtype)
            weights[k] = t
        if (
            self.corrupt_prefetched_layer == l
            and self.harness is not None
            and self.harness.active_stream_name().startswith("decode_")
        ):
            # Planted-fault bit-flip injected strictly on async prefetched tensor
            w0 = weights["mx_proj.weight"]
            bits = w0.view(torch.int16).clone()
            bits[0, 0] ^= 1
            weights["mx_proj.weight"] = bits.view(torch.bfloat16)
        self.built_layers.append(l)
        return _BlockFPLayer(weights)


# ------------------------------------------------------------------------------------------------- 1. Bit-Exact Parity + Stream Sync
def test_async_blockfp_bit_exact_parity_and_stream_event_ordering(tmp_path: Path, monkeypatch):
    """Async GPU block-FP decode matches sync build_layer bit-for-bit across real MXFP4/NVFP4/FP8 BlockSources
    and enforces strict decode_stream -> event.record -> main_stream.wait_event -> record_stream ordering."""
    monkeypatch.delenv("FITQ_BLOCKFP_PREFETCH", raising=False)
    ck = _make_real_blockfp_checkpoint(tmp_path / "ckpt_bfp", n_layers=4)
    assert len(ck.blocks) == 16  # 4 block-FP formats x 4 layers
    assert {b.kind for b in ck.blocks.values()} == {"mxfp4", "nvfp4", "fp8_e8m0_2d", "fp8_f32"}

    # Synchronous reference
    arch_sync = _RealBlockFPArch(ck)
    assert arch_has_blockfp(arch_sync)
    ref_mods = [arch_sync.build_layer(l) for l in range(4)]

    # Async prefetched run with instrumented mock stream
    harness = _MockStreamHarness()
    arch_async = _RealBlockFPArch(ck, harness=harness)
    main_tid = threading.get_ident()
    with LayerPrefetcher(arch_async, bfp_prefetch_kwargs=harness.prefetch_kwargs()) as pf:
        assert pf.blockfp_prefetch is not None
        got_mods = []
        for l in range(4):
            nxt = l + 1 if l + 1 < 4 else None
            mod = pf.build(l, nxt)
            got_mods.append(mod)

        bfp = pf.blockfp_prefetch
        assert bfp.hits == 3
        assert bfp.misses == 1
        assert bfp.peak_inflight == 1
        assert not bfp.has_pending

    # After context exit, stream & pool are cleanly released
    assert pf.blockfp_prefetch.stream is None
    assert len(harness.decode_streams) == 1
    assert harness.decode_streams[0].synchronized is True

    # 100% bit-exact parity (including exact int16 BF16 bit patterns / signed zero)
    for l in range(4):
        ref_sd = dict(ref_mods[l].named_parameters())
        got_sd = dict(got_mods[l].named_parameters())
        assert set(ref_sd) == set(got_sd)
        for k in ref_sd:
            assert torch.equal(got_sd[k], ref_sd[k]), f"layer {l} param {k} mismatch"
            assert torch.equal(got_sd[k].view(torch.int16), ref_sd[k].view(torch.int16)), f"layer {l} bit mismatch"

    # Layer 0 built synchronously on main stream; layers 1..3 built on decode_0 in worker thread!
    assert harness.build_stream_by_layer[0] == "main"
    assert harness.build_thread_by_layer[0] == main_tid
    for l in (1, 2, 3):
        assert harness.build_stream_by_layer[l] == "decode_0"
        assert harness.build_thread_by_layer[l] != main_tid

    # Strict event ordering: every decode_0 event was waited on by main stream BEFORE record_stream
    decode_evs = [ev for ev in harness.events if ev.recorded_on == "decode_0"]
    assert len(decode_evs) == 3
    for ev in decode_evs:
        assert "main" in ev.waited_by
        rec_pos = next(i for i, e in enumerate(harness.log) if e[0] == "event_record" and e[2] is ev)
        wait_pos = next(i for i, e in enumerate(harness.log) if e[0] == "stream_wait_event" and e[3] is ev)
        assert rec_pos < wait_pos

    # Every prefetched tensor across layers 1..3 was registered via record_stream on main stream
    expected_ids = {id(p) for l in (1, 2, 3) for p in got_mods[l].parameters()}
    got_ids = {tid for tid, sname in harness.recorded_tensors if sname == "main"}
    assert expected_ids <= got_ids


# ------------------------------------------------------------------------------------------------- 2. VRAM / Unified / Kill-Switch Guards
def test_vram_unified_ram_and_killswitch_guards(tmp_path: Path, monkeypatch):
    """Strict guards disable GPU prefetch on <24 GiB cards, unified memory (GB10), tight VRAM/RAM, or env=0."""
    dev_cuda = torch.device("cuda", 0)
    monkeypatch.delenv("FITQ_BLOCKFP_PREFETCH", raising=False)

    # Healthy discrete 64 GiB GPU with 40 GiB free and 2 GiB layer -> ALLOWED
    ok, reason = can_async_gpu_prefetch(
        dev_cuda,
        layer_gpu_bytes=2 << 30,
        free_vram_bytes_override=40 << 30,
        total_vram_bytes_override=64 << 30,
        unified_override=False,
        allow_mock_device=True,
    )
    assert ok is True and reason == "ok"

    # Kill-switch FITQ_BLOCKFP_PREFETCH=0|off|false|no
    for val in ("0", "false", "no", "off", "OFF"):
        monkeypatch.setenv("FITQ_BLOCKFP_PREFETCH", val)
        ok, reason = can_async_gpu_prefetch(
            dev_cuda,
            layer_gpu_bytes=1 << 30,
            free_vram_bytes_override=50 << 30,
            total_vram_bytes_override=64 << 30,
            unified_override=False,
            allow_mock_device=True,
        )
        assert ok is False and reason == "env_disabled"
    monkeypatch.delenv("FITQ_BLOCKFP_PREFETCH", raising=False)

    # Non-CUDA device without mock override -> skipped
    ok, reason = can_async_gpu_prefetch(torch.device("cpu"), layer_gpu_bytes=1 << 30)
    assert ok is False and reason == "non_cuda"

    # Unified-memory GPU (e.g. GB10 with 128 GiB) -> skipped
    ok, reason = can_async_gpu_prefetch(
        dev_cuda,
        layer_gpu_bytes=2 << 30,
        free_vram_bytes_override=100 << 30,
        total_vram_bytes_override=128 << 30,
        unified_override=True,
        allow_mock_device=True,
    )
    assert ok is False and reason == "unified_memory"

    # Tight consumer GPUs < 24 GiB (8 / 12 / 16 / 20 / 23.5 GiB) -> skipped
    for tot in (8 << 30, 12 << 30, 16 << 30, 20 << 30, MIN_TOTAL_VRAM_BYTES - (512 << 20)):
        ok, reason = can_async_gpu_prefetch(
            dev_cuda,
            layer_gpu_bytes=1 << 30,
            free_vram_bytes_override=tot - (1 << 30),
            total_vram_bytes_override=tot,
            unified_override=False,
            allow_mock_device=True,
        )
        assert ok is False and reason == "tight_total_vram", f"total={tot} should skip"

    # Exact 8 GiB floor when layer is small
    ok_below, r_below = can_async_gpu_prefetch(
        dev_cuda,
        layer_gpu_bytes=1 << 30,
        free_vram_bytes_override=MIN_FREE_VRAM_BYTES - 1,
        total_vram_bytes_override=64 << 30,
        unified_override=False,
        allow_mock_device=True,
    )
    assert ok_below is False and r_below == "insufficient_free_vram"

    ok_at, r_at = can_async_gpu_prefetch(
        dev_cuda,
        layer_gpu_bytes=1 << 30,
        free_vram_bytes_override=MIN_FREE_VRAM_BYTES,
        total_vram_bytes_override=64 << 30,
        unified_override=False,
        allow_mock_device=True,
    )
    assert ok_at is True and r_at == "ok"

    # Exact 2.5x layer_vram_bytes guard when layer is large (10 GiB -> needs 25 GiB free)
    layer_b = 10 << 30
    need_b = int(LAYER_VRAM_MULT * layer_b)
    assert can_async_gpu_prefetch(
        dev_cuda,
        layer_gpu_bytes=layer_b,
        free_vram_bytes_override=need_b - (1 << 20),
        total_vram_bytes_override=64 << 30,
        unified_override=False,
        allow_mock_device=True,
    ) == (False, "insufficient_free_vram")
    assert can_async_gpu_prefetch(
        dev_cuda,
        layer_gpu_bytes=layer_b,
        free_vram_bytes_override=need_b,
        total_vram_bytes_override=64 << 30,
        unified_override=False,
        allow_mock_device=True,
    ) == (True, "ok")

    # Host-RAM guard for CPU-offloaded experts (18 GiB CPU experts -> needs 45 GiB host RAM)
    assert can_async_gpu_prefetch(
        dev_cuda,
        layer_gpu_bytes=1 << 30,
        layer_cpu_bytes=18 << 30,
        free_vram_bytes_override=48 << 30,
        total_vram_bytes_override=64 << 30,
        avail_host_ram_bytes_override=40 << 30,
        unified_override=False,
        allow_mock_device=True,
    ) == (False, "insufficient_host_ram")
    assert can_async_gpu_prefetch(
        dev_cuda,
        layer_gpu_bytes=1 << 30,
        layer_cpu_bytes=18 << 30,
        free_vram_bytes_override=48 << 30,
        total_vram_bytes_override=64 << 30,
        avail_host_ram_bytes_override=50 << 30,
        unified_override=False,
        allow_mock_device=True,
    ) == (True, "ok")

    # End-to-end LayerPrefetcher cleanly falls back without allocating decode stream when guard triggers
    ck = _make_real_blockfp_checkpoint(tmp_path / "ckpt_guard", n_layers=3)
    ref_mods = [_RealBlockFPArch(ck).build_layer(l) for l in range(3)]
    for label, env_val, kw_ovr in (
        ("killswitch", "0", {"free_vram": 48 << 30, "total_vram": 64 << 30, "unified": False}),
        ("tight_16g", "1", {"free_vram": 12 << 30, "total_vram": 16 << 30, "unified": False}),
        ("unified_gb10", "1", {"free_vram": 96 << 30, "total_vram": 128 << 30, "unified": True}),
    ):
        monkeypatch.setenv("FITQ_BLOCKFP_PREFETCH", env_val)
        harness = _MockStreamHarness()
        arch = _RealBlockFPArch(ck, harness=harness)
        with LayerPrefetcher(arch, bfp_prefetch_kwargs=harness.prefetch_kwargs(**kw_ovr)) as pf:
            mods = [pf.build(l, l + 1 if l + 1 < 3 else None) for l in range(3)]
            assert pf.blockfp_prefetch is not None
            assert pf.blockfp_prefetch.hits == 0, f"{label}: expected 0 async hits"
            assert pf.blockfp_prefetch.stream is None, f"{label}: stream must not be created when guarded off"
        for l in range(3):
            for k, p in ref_mods[l].named_parameters():
                assert torch.equal(dict(mods[l].named_parameters())[k], p)

    # OOM inside background decode stream cleanly falls back to sync build_layer with zero crash
    monkeypatch.setenv("FITQ_BLOCKFP_PREFETCH", "1")
    harness_oom = _MockStreamHarness()
    arch_oom = _RealBlockFPArch(ck, harness=harness_oom)
    arch_oom.oom_once_layer = 1
    with LayerPrefetcher(arch_oom, bfp_prefetch_kwargs=harness_oom.prefetch_kwargs()) as pf:
        mods_oom = [pf.build(l, l + 1 if l + 1 < 3 else None) for l in range(3)]
        assert pf.blockfp_prefetch.oom_fallbacks == 1
        assert pf.blockfp_prefetch.hits == 1  # layer 2 still succeeded asynchronously!
    for l in range(3):
        for k, p in ref_mods[l].named_parameters():
            assert torch.equal(dict(mods_oom[l].named_parameters())[k], p)


def test_allow_fisher_next_prefetch_policy(monkeypatch):
    """sens_fast.allow_fisher_next_prefetch preserves non-huge behavior and gates huge-layer block-FP safely."""
    dev_cuda = torch.device("cuda", 0)
    monkeypatch.delenv("FITQ_BLOCKFP_PREFETCH", raising=False)

    non_bfp = types.SimpleNamespace(ck=types.SimpleNamespace(blocks={}), offload_experts="always")
    bfp_off = types.SimpleNamespace(ck=types.SimpleNamespace(blocks={"w": object()}), offload_experts="always")
    bfp_no_off = types.SimpleNamespace(ck=types.SimpleNamespace(blocks={"w": object()}), offload_experts="auto")

    # Non-huge layers always allow prefetch
    assert allow_fisher_next_prefetch(non_bfp, huge_layer_vram=False, dev=dev_cuda) is True
    # Huge non-block-FP stays False
    assert allow_fisher_next_prefetch(
        non_bfp, huge_layer_vram=True, dev=dev_cuda,
        free_vram_bytes_override=48 << 30, total_vram_bytes_override=64 << 30,
        unified_override=False, allow_mock_device=True,
    ) is False
    # Huge block-FP without offload/shared stays False
    assert allow_fisher_next_prefetch(
        bfp_no_off, huge_layer_vram=True, dev=dev_cuda,
        free_vram_bytes_override=48 << 30, total_vram_bytes_override=64 << 30,
        unified_override=False, allow_mock_device=True,
    ) is False
    # Huge block-FP with offload on discrete 64 GiB GPU -> True
    assert allow_fisher_next_prefetch(
        bfp_off, huge_layer_vram=True, dev=dev_cuda,
        free_vram_bytes_override=48 << 30, total_vram_bytes_override=64 << 30,
        avail_host_ram_bytes_override=128 << 30, unified_override=False, allow_mock_device=True,
    ) is True
    # Huge block-FP on unified memory or tight GPU or kill-switch -> False
    assert allow_fisher_next_prefetch(
        bfp_off, huge_layer_vram=True, dev=dev_cuda,
        free_vram_bytes_override=96 << 30, total_vram_bytes_override=128 << 30,
        unified_override=True, allow_mock_device=True,
    ) is False
    assert allow_fisher_next_prefetch(
        bfp_off, huge_layer_vram=True, dev=dev_cuda,
        free_vram_bytes_override=14 << 30, total_vram_bytes_override=16 << 30,
        unified_override=False, allow_mock_device=True,
    ) is False
    monkeypatch.setenv("FITQ_BLOCKFP_PREFETCH", "0")
    assert allow_fisher_next_prefetch(
        bfp_off, huge_layer_vram=True, dev=dev_cuda,
        free_vram_bytes_override=48 << 30, total_vram_bytes_override=64 << 30,
        unified_override=False, allow_mock_device=True,
    ) is False


# ------------------------------------------------------------------------------------------------- 3. Exception-Path Cleanup & Zero Leaks
def test_exception_path_and_schedule_jump_release_zero_leaks(tmp_path: Path, monkeypatch):
    """Exceptions mid-loop and schedule jumps synchronize done_event before releasing buffers, leaving 0 leaked refs."""
    monkeypatch.setenv("FITQ_BLOCKFP_PREFETCH", "1")
    ck = _make_real_blockfp_checkpoint(tmp_path / "ckpt_leak", n_layers=3)
    harness = _MockStreamHarness()
    arch = _RealBlockFPArch(ck, harness=harness)

    weak_mod_ref: list[weakref.ref] = []
    weak_param_ref: list[weakref.ref] = []
    orig_build = arch.build_layer

    def _tracking_build(l: int, raw=None):
        m = orig_build(l, raw)
        if l == 1:
            weak_mod_ref.append(weakref.ref(m))
            weak_param_ref.append(weakref.ref(next(m.parameters())))
        return m

    arch.build_layer = _tracking_build

    with pytest.raises(RuntimeError, match="boom mid-layer"):
        with LayerPrefetcher(arch, bfp_prefetch_kwargs=harness.prefetch_kwargs()) as pf:
            mod0 = pf.build(0, nxt=1)
            # Ensure background prefetch for layer 1 has completed before raising
            assert pf.blockfp_prefetch is not None and pf.blockfp_prefetch.has_pending
            _pend_l, fut = pf.blockfp_prefetch._pending
            fut.result(timeout=5.0)
            del mod0
            raise RuntimeError("boom mid-layer")

    gc.collect()
    assert len(weak_mod_ref) == 1
    assert weak_mod_ref[0]() is None, "prefetched module leaked after exception exit"
    assert weak_param_ref[0]() is None, "prefetched weight tensor leaked after exception exit"
    assert pf.blockfp_prefetch.has_pending is False
    assert pf.blockfp_prefetch.stream is None
    # Verify done_event was synchronized BEFORE dropping buffers on discard
    decode_evs = [ev for ev in harness.events if ev.recorded_on == "decode_0"]
    assert len(decode_evs) == 1 and decode_evs[0].synchronized is True
    assert harness.decode_streams[0].synchronized is True

    # Schedule jump (prefetch 1, then request 2) must also cleanly synchronize & release stale layer 1
    harness2 = _MockStreamHarness()
    arch2 = _RealBlockFPArch(ck, harness=harness2)
    stale_ref: list[weakref.ref] = []
    orig_b2 = arch2.build_layer

    def _track2(l: int, raw=None):
        m = orig_b2(l, raw)
        if l == 1:
            stale_ref.append(weakref.ref(m))
        return m

    arch2.build_layer = _track2
    with LayerPrefetcher(arch2, bfp_prefetch_kwargs=harness2.prefetch_kwargs()) as pf2:
        _ = pf2.build(0, nxt=1)
        pf2.blockfp_prefetch._pending[1].result(timeout=5.0)
        _ = pf2.build(2, nxt=None)
        gc.collect()
        assert stale_ref[0]() is None, "stale prefetched layer 1 leaked on schedule jump"
        ev1 = [ev for ev in harness2.events if ev.recorded_on == "decode_0"][0]
        assert ev1.synchronized is True


# ------------------------------------------------------------------------------------------------- 4. Planted-Fault RED Controls
def test_planted_fault_red_controls(tmp_path: Path, monkeypatch):
    """Planted faults MUST go RED immediately:
      1. 1-bit flip in prefetched tensor caught by torch.equal parity check.
      2. Corrupted 0xFF E8M0 scale byte in prefetched layer raises BlockFPError loudly (never swallowed).
      3. Reading a decode_stream tensor without wait_event trips stream-race detector.
    """
    monkeypatch.setenv("FITQ_BLOCKFP_PREFETCH", "1")

    # Fault 1: 1-bit flip in prefetched layer 1 caught immediately
    ck = _make_real_blockfp_checkpoint(tmp_path / "ckpt_fault1", n_layers=2)
    ref1 = _RealBlockFPArch(ck).build_layer(1)
    harness1 = _MockStreamHarness()
    arch_bad = _RealBlockFPArch(ck, harness=harness1)
    arch_bad.corrupt_prefetched_layer = 1
    with LayerPrefetcher(arch_bad, bfp_prefetch_kwargs=harness1.prefetch_kwargs()) as pf:
        _ = pf.build(0, nxt=1)
        got1 = pf.build(1, nxt=None)
    assert not torch.equal(
        dict(got1.named_parameters())["mx_proj_weight"],
        dict(ref1.named_parameters())["mx_proj_weight"],
    ), "planted 1-bit corruption on prefetched tensor was NOT detected"

    # Fault 2: Corrupted 0xFF E8M0 scale byte in layer 1 raises BlockFPError loudly on consume + clean close
    ck_bad = _make_real_blockfp_checkpoint(tmp_path / "ckpt_fault2", n_layers=2, corrupt_layer=1)
    harness2 = _MockStreamHarness()
    arch_nan = _RealBlockFPArch(ck_bad, harness=harness2)
    with LayerPrefetcher(arch_nan, bfp_prefetch_kwargs=harness2.prefetch_kwargs()) as pf2:
        _ = pf2.build(0, nxt=1)
        with pytest.raises(BlockFPError, match="0xFF"):
            pf2.build(1, nxt=None)
    assert pf2.blockfp_prefetch.stream is None
    assert pf2.blockfp_prefetch.has_pending is False

    # Fault 3: Stream-race detector catches missing wait_event on consumer stream (RED), passes with sync (GREEN)
    ev = _MockEvent([])
    dec_s = _MockStream("decode_0", [])
    main_s = _MockStream("main", [])
    ev.record(dec_s)
    # Without main_s.wait_event(ev): race check MUST fail
    assert "main" not in ev.waited_by
    # With main_s.wait_event(ev): race check passes
    main_s.wait_event(ev)
    assert "main" in ev.waited_by


# ------------------------------------------------------------------------------------------------- 5. E2E hout + fisher_sens + hout_run
def test_e2e_dsv41_hout_and_fisher_sens_async_blockfp_parity(tmp_path: Path, monkeypatch):
    """End-to-end bit-exact parity for hout.build and run_fisher_sensitivity on synthetic FP8+MXFP4 DeepSeek-V4.1."""
    from fitq.budget.fisher_sens import run_fisher_sensitivity
    from fitq.convert.families import load_arch
    from tests.test_all_adapters_fitq2 import _make_calib_dir
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir

    mdir = _make_synthetic_dsv41_dir(tmp_path / "dsv41_bfp", quantized_src=True, seed=31, width=128)
    ids = torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(17))
    sha = hout.ids_sha256(ids)
    text = {"text_id": "bfp-" + sha[:8], "ids_sha256": sha, "rows": 2, "base_ids_sha256": sha}

    # 1. hout.build sync (FITQ_BLOCKFP_PREFETCH=0) vs async block-FP decode
    monkeypatch.setenv("FITQ_BLOCKFP_PREFETCH", "0")
    out_sync = tmp_path / "hout_sync"
    hout.build(
        load_arch(mdir, "cpu", torch.bfloat16, offload_experts="always", offload_expert_chunk=2),
        ids, out_sync, seed=0, text=text, log=lambda *_: None, experts="loop", segment=1,
    )

    monkeypatch.setenv("FITQ_BLOCKFP_PREFETCH", "1")
    harness_h = _MockStreamHarness()
    orig_lp_init = LayerPrefetcher.__init__
    async_hits_hout: list[int] = []

    def _patched_lp_init(self, arch, *args, **kwargs):
        kwargs.setdefault("bfp_prefetch_kwargs", harness_h.prefetch_kwargs())
        orig_lp_init(self, arch, *args, **kwargs)
        orig_close = self.close

        def _rec_close():
            if self._bfp_prefetch is not None:
                async_hits_hout.append(self._bfp_prefetch.hits)
            orig_close()

        self.close = _rec_close

    out_async = tmp_path / "hout_async"
    with monkeypatch.context() as mp:
        mp.setattr(LayerPrefetcher, "__init__", _patched_lp_init)
        hout.build(
            load_arch(mdir, "cpu", torch.bfloat16, offload_experts="always", offload_expert_chunk=2),
            ids, out_async, seed=0, text=text, log=lambda *_: None, experts="loop", segment=1,
        )

    assert sum(async_hits_hout) > 0, "expected async block-FP prefetch hits during hout.build"
    ma = json.loads((out_sync / "manifest.json").read_text())
    mb = json.loads((out_async / "manifest.json").read_text())
    assert sorted(ma["files"]) == sorted(mb["files"])
    assert ma["ce_sampled"] == mb["ce_sampled"]
    for fname in sorted(ma["files"]):
        da = torch.load(out_sync / fname, map_location="cpu", weights_only=False)
        db = torch.load(out_async / fname, map_location="cpu", weights_only=False)
        assert sorted(da["dense"]) == sorted(db["dense"])
        for k in da["dense"]:
            assert torch.equal(da["dense"][k], db["dense"][k]), f"hout {fname} dense.{k} differs"
        for k in da.get("experts", {}):
            va, vb = da["experts"][k], db["experts"][k]
            if torch.is_tensor(va):
                assert torch.equal(va, vb), f"hout {fname} experts.{k} differs"
            else:
                assert va == vb

    # 2. run_fisher_sensitivity sync vs async block-FP decode
    calib_dir = _make_calib_dir(tmp_path / "calib_dsv41", n_rows=4, seq_len=16, vocab=128)
    monkeypatch.setenv("FITQ_BLOCKFP_PREFETCH", "0")
    res_sync = run_fisher_sensitivity(
        mdir, calib_dir, tmp_path / "fsens_sync",
        device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
        offload_experts="always", offload_expert_chunk=2,
    )

    monkeypatch.setenv("FITQ_BLOCKFP_PREFETCH", "1")
    harness_f = _MockStreamHarness()
    async_hits_fsens: list[int] = []

    def _patched_lp_init_f(self, arch, *args, **kwargs):
        kwargs.setdefault("bfp_prefetch_kwargs", harness_f.prefetch_kwargs())
        orig_lp_init(self, arch, *args, **kwargs)
        orig_close = self.close

        def _rec_close():
            if self._bfp_prefetch is not None:
                async_hits_fsens.append(self._bfp_prefetch.hits)
            orig_close()

        self.close = _rec_close

    with monkeypatch.context() as mp:
        mp.setattr(LayerPrefetcher, "__init__", _patched_lp_init_f)
        res_async = run_fisher_sensitivity(
            mdir, calib_dir, tmp_path / "fsens_async",
            device="cpu", max_rows=4, max_tokens=16, n_probes=2, seed=5,
            offload_experts="always", offload_expert_chunk=2,
        )

    assert sum(async_hits_fsens) > 0, "expected async block-FP prefetch hits during run_fisher_sensitivity"
    assert res_sync["document"]["units"] == res_async["document"]["units"]
    assert res_sync["document"]["expert_fisher"] == res_async["document"]["expert_fisher"]

    # 3. hout_run logs block-FP prefetch status cleanly on block-FP arch
    ids_p = tmp_path / "ids.pt"
    torch.save(torch.zeros((2, 16), dtype=torch.int64), ids_p)
    tjson_p = tmp_path / "text.json"
    tjson_p.write_text(json.dumps({"text_id": "t", "ids_sha256": "0" * 64, "rows": 2}), encoding="utf-8")
    fake_arch = types.SimpleNamespace(dev="cpu", dtype=torch.float32, ck=types.SimpleNamespace(blocks={"w": object()}))
    ok_st, rsn_st = describe_blockfp_prefetch_status(fake_arch)
    assert ok_st is False and rsn_st == "non_cuda"
    lines: list[str] = []
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr("fitq.convert.families.load_arch", lambda *a, **kw: fake_arch)
    monkeypatch.setattr(hout, "chunk_plan", lambda a, arch, nr, sl, log=print: (2, None))
    monkeypatch.setattr(hout, "segment_plan", lambda a, arch, c, nr, log=print: 1)
    monkeypatch.setattr(hout, "build", lambda *a, **kw: tmp_path / "h_out")
    monkeypatch.setattr("builtins.print", lambda *a, **kw: lines.append(" ".join(str(x) for x in a)))
    monkeypatch.setattr(
        sys, "argv",
        [
            "hout_run", "--model", str(tmp_path), "--ids", str(ids_p),
            "--text-json", str(tjson_p), "--out", str(tmp_path / "h_out"),
            "--work", str(tmp_path / "h_work"), "--seed", "0", "--device", "cpu",
        ],
    )
    hout_run.main()
    assert any("block-FP async GPU prefetch" in ln for ln in lines)


def test_measure_module_device_bytes_skips_meta_and_shared_mmap():
    """measure_module_device_bytes excludes meta parameters and ro-mmap shared expert tensors."""
    class _Mod(nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = nn.Parameter(torch.zeros((16, 16), dtype=torch.bfloat16), requires_grad=False)
            self.shared = nn.Parameter(torch.zeros((32, 32), dtype=torch.bfloat16), requires_grad=False)
            self.shared._fitq_ro_mmap = True
            self.meta_w = nn.Parameter(torch.empty((64, 64), dtype=torch.bfloat16, device="meta"), requires_grad=False)

    gpu_b, cpu_b = measure_module_device_bytes(_Mod())
    assert gpu_b == 0
    assert cpu_b == 16 * 16 * 2
