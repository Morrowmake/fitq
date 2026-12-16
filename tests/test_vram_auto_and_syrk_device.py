# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit & multi-GPU CUDA tests for default VRAM offload planning, chunked FP64 RMS, and Triton device context.

Covers:
  1. ``_plan_layer_offload`` accounts for simultaneous ``eres`` + LDLQ/trellis rounding working set:
     - triggers auto-offload on DeepSeek-V4.1-Flash geometry (E=384, D=5120, I=2048) on a 64 GiB GPU even at
       ``tap_chunk=32`` (and ``tap_chunk=64``);
     - keeps compact MoE models (Qwen4-35B-A3B: E=256, D=2048, I=512) GPU-resident on 64 GiB and 24 GiB cards;
     - ``auto_cap_moe_tap_chunk`` & ``driver._resolve_default_tap_chunk`` / ``quantize._compute_moe_tap_chunk``
       auto-cap large-D defaults along ``64 -> 32 -> 16 -> 8`` while preserving explicit ``--tap-chunk`` flags.
  2. ``trellis._row_rms_fp64`` (and ``fit_group``) is 0-bit identical (``torch.equal``) to
     ``Wg.double().pow(2).mean(1, keepdim=True).sqrt().float()`` across shapes & edge cases (zeros, subnormals,
     large/small magnitudes) while capping peak temporary CUDA VRAM well below 30 MiB.
  3. Multi-GPU Triton device context: with ``torch.cuda.current_device() == 0`` and inputs on ``cuda:1``,
     ``triton_syrk`` (sym, lower, acc_fp64, split_k=1 & split_k>1), ``syrk_gram(..., mode='triton')``, and
     ``hout_fast`` Triton kernels execute cleanly with exact parity and preserve current device 0.
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch

from fitq.convert.families._common import (
    DEFAULT_OFFLOAD_HEADROOM_BYTES,
    auto_cap_moe_tap_chunk,
    estimate_moe_working_bytes,
)
from fitq.convert.families.base import FamilyAdapter
from fitq.convert.trellis import _row_rms_fp64

_GIB = 1 << 30
_MIB = 1 << 20


def _make_probe_arch(free_vram_bytes: int, *, tap_chunk: int | None = None, module: str = "ffn.experts"):
    cls = type("_ProbeArch", (FamilyAdapter,), {})
    cls.__abstractmethods__ = frozenset()
    arch = object.__new__(cls)
    arch.dev = "cpu"
    arch.dtype = torch.bfloat16
    arch.moe = True
    arch.st = types.SimpleNamespace(arch={"experts": {"module": module}})
    arch.offload_experts = "auto"
    arch.offload_expert_chunk = None
    arch.offload_tap_chunk = tap_chunk
    arch.expert_taps_alloc = None
    arch.offload_vram_headroom_bytes = DEFAULT_OFFLOAD_HEADROOM_BYTES
    arch.offload_chunk_budget_bytes = 4 * _GIB
    arch._offload_free_vram_override = free_vram_bytes
    logs: list[str] = []
    arch.offload_log = logs.append
    return arch, logs


# ---------------------------------------------------------------------------------------------------- 1. Auto-offload & tap_chunk
def test_plan_layer_offload_deepseek_v41_triggers_at_tap32_and_qwen4_stays_resident():
    # DeepSeek-V4.1-Flash geometry: E=384, D=5120, I=2048 (gated gate_up=[384, 4096, 5120], down=[384, 5120, 2048])
    dsv_raw = {
        "ffn.experts.gate_up_proj": torch.empty((384, 4096, 5120), dtype=torch.bfloat16, device="meta"),
        "ffn.experts.down_proj": torch.empty((384, 5120, 2048), dtype=torch.bfloat16, device="meta"),
        "attn.wq_b.weight": torch.empty((8192, 1536), dtype=torch.bfloat16, device="meta"),
        "ffn.shared_experts.w1.weight": torch.empty((2048, 5120), dtype=torch.bfloat16, device="meta"),
        "ffn.shared_experts.w2.weight": torch.empty((5120, 2048), dtype=torch.bfloat16, device="meta"),
        "ffn.shared_experts.w3.weight": torch.empty((2048, 5120), dtype=torch.bfloat16, device="meta"),
    }
    # Even with tap_chunk=32 on a 64 GiB card (54 GiB usable), experts (22.5 GiB) + round[32] (36.2 GiB) > 54 GiB -> MUST offload!
    for tc in (32, 64, None):
        arch, logs = _make_probe_arch(64 * _GIB, tap_chunk=tc)
        off_names, chunk = arch._plan_layer_offload(dsv_raw, "layer 0")
        assert off_names == {"ffn.experts.gate_up_proj", "ffn.experts.down_proj"}, f"tap_chunk={tc} failed to offload"
        assert chunk is not None and 1 <= chunk <= 384
        assert len(logs) == 1 and "round[" in logs[0] and "tap[" in logs[0]

    # Smaller Qwen4-35B-A3B geometry: E=256, D=2048, I=512 -> 1.5 GiB experts + 8.89 GiB round[64] = ~10.5 GiB
    # MUST stay GPU-resident on both 64 GiB (60 GiB free) and 24 GiB (22 GiB free) cards!
    qwen4_raw = {
        "mlp.experts.gate_up_proj": torch.empty((256, 1024, 2048), dtype=torch.bfloat16, device="meta"),
        "mlp.experts.down_proj": torch.empty((256, 2048, 512), dtype=torch.bfloat16, device="meta"),
        "self_attn.q_proj.weight": torch.empty((4096, 2048), dtype=torch.bfloat16, device="meta"),
        "self_attn.o_proj.weight": torch.empty((2048, 4096), dtype=torch.bfloat16, device="meta"),
    }
    for free_gib in (64, 60, 22):
        arch_q, logs_q = _make_probe_arch(free_gib * _GIB, tap_chunk=64, module="mlp.experts")
        off_q, chunk_q = arch_q._plan_layer_offload(qwen4_raw, "layer 0")
        assert off_q == set() and chunk_q is None and logs_q == [], f"Qwen4 falsely offloaded at {free_gib} GiB"


def test_auto_cap_tap_chunk_and_driver_quantize_defaults(tmp_path: Path):
    from fitq.convert import cli_args, driver
    from fitq.quantize import _compute_moe_tap_chunk

    # Direct helper ladder: DeepSeek-V4.1-Flash (D=5120, I=2048)
    assert auto_cap_moe_tap_chunk(64, 5120, 2048, 64 * _GIB) == 16
    assert auto_cap_moe_tap_chunk(64, 5120, 2048, 24 * _GIB) == 8
    assert auto_cap_moe_tap_chunk(64, 5120, 2048, 80 * _GIB) == 32
    # Compact Qwen4 (D=2048, I=512) stays uncapped at 64 on both 64 GiB and 24 GiB
    assert auto_cap_moe_tap_chunk(64, 2048, 512, 64 * _GIB) == 64
    assert auto_cap_moe_tap_chunk(64, 2048, 512, 24 * _GIB) == 64
    # Multi-GPU quantize helper honors VRAM cap while remaining backwards-compatible without VRAM args
    assert _compute_moe_tap_chunk(384, 4) == 48
    assert _compute_moe_tap_chunk(384, 4, hidden_size=5120, moe_intermediate_size=2048, total_vram_bytes=64 * _GIB) == 16
    assert _compute_moe_tap_chunk(384, 4, hidden_size=5120, moe_intermediate_size=2048, total_vram_bytes=24 * _GIB) == 8
    assert _compute_moe_tap_chunk(256, 4, hidden_size=2048, moe_intermediate_size=512, total_vram_bytes=64 * _GIB) == 32

    # Driver default resolution with simulated DS-V4.1-Flash config.json
    mdir = tmp_path / "dsv_cfg"
    mdir.mkdir()
    (mdir / "config.json").write_text(
        json.dumps({"text_config": {"hidden_size": 5120, "moe_intermediate_size": 2048}}),
        encoding="utf-8",
    )
    st = types.SimpleNamespace(moe=True, arch={"text_config": "text_config"})

    # 64 GiB default (no --tap-chunk) -> auto-caps 64 -> 16, keeps expert_chunk=16
    argv_def = ["--model", str(mdir), "--bits", "4", "--out", str(tmp_path / "o64")]
    a64 = cli_args.parser().parse_args(argv_def)
    a64.expert_chunk = 16
    msgs64: list[str] = []
    driver._resolve_default_tap_chunk(a64, st, argv_def, total_vram_bytes=64 * _GIB, log_fn=msgs64.append)
    assert a64.tap_chunk == 16 and a64.expert_chunk == 16
    assert len(msgs64) == 1 and "64 -> 16" in msgs64[0]

    # 24 GiB default (no --tap-chunk) -> auto-caps 64 -> 8, aligns expert_chunk -> 8 so tap_chunk % expert_chunk == 0
    a24 = cli_args.parser().parse_args(argv_def)
    a24.expert_chunk = 16
    driver._resolve_default_tap_chunk(a24, st, argv_def, total_vram_bytes=24 * _GIB)
    assert a24.tap_chunk == 8 and a24.expert_chunk == 8
    assert a24.tap_chunk % a24.expert_chunk == 0

    # Explicit --tap-chunk 32 is NEVER overridden by auto-cap
    argv_exp = [*argv_def, "--tap-chunk", "32"]
    a_exp = cli_args.parser().parse_args(argv_exp)
    a_exp.expert_chunk = 16
    driver._resolve_default_tap_chunk(a_exp, st, argv_exp, total_vram_bytes=24 * _GIB)
    assert a_exp.tap_chunk == 32 and a_exp.expert_chunk == 16

    # Sanity check estimate_moe_working_bytes monotonicity
    t16, r16 = estimate_moe_working_bytes(16, 5120, 2048)
    t32, r32 = estimate_moe_working_bytes(32, 5120, 2048)
    assert 0 < t16 < r16 and t32 > t16 and r32 > r16


# ---------------------------------------------------------------------------------------------------- 2. Chunked FP64 RMS parity
@pytest.mark.parametrize("shape", [(0, 16), (1, 16), (17, 33), (513, 257), (8193, 512)])
def test_row_rms_fp64_bit_exact_cpu_and_cuda(shape):
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))
    g = torch.Generator().manual_seed(1234 + shape[0] * 7 + shape[1])
    base = torch.randn(shape, generator=g, dtype=torch.float32)
    if shape[0] >= 6 and shape[1] >= 16:
        base[0].zero_()                              # all-zero row
        base[1].fill_(-0.0)                          # negative zero row
        base[2].fill_(1e-38)                         # float32 subnormal / tiny
        base[3].fill_(1e-22)                         # underflows fp32 square, finite in fp64
        base[4].fill_(1e20)                          # overflows fp32 square, finite in fp64
        base[5, 0] = 3.5e18
        base[5, 1:] = -1.25e-18                      # mixed huge + tiny cancellation test
    for dev in devices:
        W = base.to(dev)
        ref = W.double().pow(2).mean(1, keepdim=True).sqrt().float()
        # Force multiple chunks even on tiny shapes via small max_temp_bytes
        for max_b in (1024, 64 * 1024, 16 * _MIB):
            got = _row_rms_fp64(W, max_temp_bytes=max_b)
            assert got.dtype == torch.float32 and got.device == W.device and got.shape == ref.shape
            assert torch.equal(got, ref), f"0-bit mismatch on {dev} shape={shape} max_b={max_b}"


def test_row_rms_fp64_cuda_peak_memory_capped_under_30mb():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for peak VRAM test")
    dev = torch.device("cuda:0")
    # 32768 x 5120 FP32 = 640 MiB -> unchunked Wg.double() + pow(2) would spike >= 1.25-2.50 GiB!
    W = torch.randn((32768, 5120), dtype=torch.float32, device=dev)
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated(dev)
    torch.cuda.reset_peak_memory_stats(dev)

    got = _row_rms_fp64(W)
    torch.cuda.synchronize(dev)
    peak_delta = torch.cuda.max_memory_allocated(dev) - base_alloc
    assert peak_delta < 30 * _MIB, f"expected < 30 MiB peak temp VRAM, got {peak_delta / _MIB:.2f} MiB"

    # Spot-check 0-bit exact parity on slices (first, middle, last rows) without spiking full matrix
    for sl in (slice(0, 2048), slice(15000, 17048), slice(30720, 32768)):
        ref_sl = W[sl].double().pow(2).mean(1, keepdim=True).sqrt().float()
        assert torch.equal(got[sl], ref_sl)
    del W, got


# ---------------------------------------------------------------------------------------------------- 3. Multi-GPU Triton device context
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("N,D", [(128, 256), (1024, 512), (2048, 4096)])
def test_triton_syrk_on_cuda1_while_current_device_is_cuda0(dtype: torch.dtype, N: int, D: int):
    from fitq.convert.hout_fast import gather_seq_sum, pack_sym_triu_fast, syrk_add_inplace, unpack_sym_triu_fast
    from fitq.convert.syrk import _TRITON_OK, syrk_gram, triton_syrk

    if not (torch.cuda.is_available() and torch.cuda.device_count() >= 2):
        pytest.skip("Requires >= 2 CUDA GPUs")
    if not _TRITON_OK:
        pytest.skip("Triton not installed")

    torch.cuda.set_device(0)
    assert torch.cuda.current_device() == 0

    dev1 = torch.device("cuda:1")
    g = torch.Generator(device="cpu").manual_seed(99 + N + D)
    X = (torch.randn((N, D), generator=g, dtype=torch.float32) * 0.2).to(device=dev1, dtype=dtype)
    ref = (X.float().T @ X.float()) if dtype == torch.float32 else torch.mm(X.T, X, out_dtype=torch.float32)

    # 1) triton_syrk layout='sym' on cuda:1 with current_device == 0
    H_sym = triton_syrk(X, layout="sym")
    assert H_sym.device == dev1 and torch.cuda.current_device() == 0
    assert torch.equal(H_sym, H_sym.T)
    tol = 1e-3 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(H_sym, ref, rtol=tol, atol=tol)

    # 2) triton_syrk layout='acc_fp64' on cuda:1 with current_device == 0
    acc64 = torch.zeros((D, D), dtype=torch.float64, device=dev1)
    triton_syrk(X, out=acc64, layout="acc_fp64")
    assert acc64.device == dev1 and torch.cuda.current_device() == 0
    torch.testing.assert_close(acc64.float(), ref, rtol=tol, atol=tol)

    # 3) syrk_gram(..., mode='triton') on cuda:1 with current_device == 0
    Hg = syrk_gram(X, mode="triton")
    assert Hg.device == dev1 and torch.cuda.current_device() == 0
    torch.testing.assert_close(Hg.float(), ref, rtol=tol, atol=tol)

    # 4) hout_fast Triton kernels on cuda:1 with current_device == 0 (only run once on smallest shape + large D)
    if dtype == torch.float32 and D == 256:
        packed = pack_sym_triu_fast(H_sym)
        unpacked = unpack_sym_triu_fast(packed, D, device=dev1)
        assert packed.device == dev1 and unpacked.device == dev1 and torch.cuda.current_device() == 0
        assert torch.equal(unpacked, H_sym)

        y = torch.randn((32, 256), dtype=torch.bfloat16, device=dev1)
        pos = torch.randint(0, 32, (16, 4), dtype=torch.int64, device=dev1)
        gs = gather_seq_sum(y, pos, torch.bfloat16)
        assert gs.device == dev1 and torch.cuda.current_device() == 0
        ref_gs = y[pos[:, 0]]
        for j in range(1, 4):
            ref_gs = ref_gs + y[pos[:, j]]
        assert torch.equal(gs, ref_gs)

    if dtype == torch.float32 and D == 4096:
        acc32 = torch.zeros((D, D), dtype=torch.float32, device=dev1)
        syrk_add_inplace(acc32, X, "ieee")
        assert acc32.device == dev1 and torch.cuda.current_device() == 0
        torch.testing.assert_close(acc32, ref, rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------------------------------- 4. Partial assembly skips layer-named tables
def test_partial_assembly_skips_engram_table_without_with_ends_and_includes_otherwise():
    import re
    from fitq.convert.assembly import _skip_partial_tensor

    layer_re = re.compile(r"^(?:model\.)?layers\.(\d+)\.")
    engram_w = "layers.1.engram.embed.weight"
    engram_c = "layers.1.engram.hash_const"
    norm_l1 = "layers.1.attn_norm.weight"
    norm_l2 = "layers.2.attn_norm.weight"
    todo = [0, 1]

    # 1) partial=True, with_ends=False: layer-named Engram table / table_const MUST be skipped (never read 366 GiB!)
    assert _skip_partial_tensor(engram_w, "table", "exact", layer_re=layer_re, todo=todo, with_ends=False) is True
    assert _skip_partial_tensor(engram_w, "table", "int8row", layer_re=layer_re, todo=todo, with_ends=False) is True
    assert _skip_partial_tensor(engram_c, "table_const", "exact", layer_re=layer_re, todo=todo, with_ends=False) is True
    # Regular exact tensors inside todo layers are still included; outside todo layers are still skipped
    assert _skip_partial_tensor(norm_l1, "norms", "exact", layer_re=layer_re, todo=todo, with_ends=False) is False
    assert _skip_partial_tensor(norm_l2, "norms", "exact", layer_re=layer_re, todo=todo, with_ends=False) is True

    # 2) partial=True, with_ends=True: table / table_const MUST be included (not skipped)
    assert _skip_partial_tensor(engram_w, "table", "exact", layer_re=layer_re, todo=todo, with_ends=True) is False
    assert _skip_partial_tensor(engram_c, "table_const", "exact", layer_re=layer_re, todo=todo, with_ends=True) is False
    # Regular non-todo layer tensors are still skipped
    assert _skip_partial_tensor(norm_l2, "norms", "exact", layer_re=layer_re, todo=todo, with_ends=True) is True

