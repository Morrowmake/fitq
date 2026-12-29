# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for shared packed FP4/FP8 GPU-LUT dequantization across all FITQ block-FP formats and model families."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from fitq.format import blockfp
from fitq.format import blockfp_gpu
from fitq.format.blockfp import BlockFPError
from fitq.format.blockfp_gpu import (
    PackedBlockFP,
    dequant_blockfp,
    dequant_fp8_e8m0_2d,
    dequant_fp8_f32,
    dequant_mxfp4,
    dequant_mxfp4_batch,
    dequant_mxfp8,
    dequant_mxfp8_batch,
    dequant_nvfp4,
    dequant_nvfp4_batch,
    materialize_tensor,
)


def _dev() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _all_finite_u8(table: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.isfinite(table)).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------- 1. Format Exactness + Controls
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")),
])
def test_shared_mxfp4_bit_exact_and_controls(device):
    dev = torch.device(device)
    rng = np.random.default_rng(101)
    E, N, K = 4, 32, 64
    # Include all 256 packed byte combinations (every nibble pair including -0.0) in expert 0
    data = rng.integers(0, 256, size=(E, N, K // 2), dtype=np.uint8)
    data[0, :8, :] = np.arange(256, dtype=np.uint8).reshape(8, 32)
    scale = rng.integers(115, 138, size=(E, N, K // 32), dtype=np.uint8)

    ref_f32 = torch.stack([torch.from_numpy(blockfp.mxfp4_values(data[e], scale[e])) for e in range(E)])
    got_u8 = dequant_mxfp4(data, scale, device=dev)
    got_i8 = dequant_mxfp4(data.view(np.int8), scale, device=dev)
    got_alias = dequant_blockfp("fp4_e8m0", data, scale, device=dev)
    got_batch = dequant_mxfp4_batch([data[e] for e in range(E)], [scale[e] for e in range(E)], device=dev)
    for got in (got_u8, got_i8, got_alias, got_batch):
        # Compare the bit patterns, including signed zero.
        assert torch.equal(got.cpu().view(torch.int32), ref_f32.view(torch.int32))
    got_bf = dequant_mxfp4(data, scale, device=dev, dtype=torch.bfloat16)
    assert torch.equal(got_bf.cpu().view(torch.int16), ref_f32.to(torch.bfloat16).view(torch.int16))

    # Boundary scales may be finite, depending on the element values.
    edge_data = np.repeat(np.array([[0x77], [0x11], [0x81]], dtype=np.uint8), 16, axis=1)
    edge_scale = np.array([[252], [253], [254]], dtype=np.uint8)
    expected = torch.from_numpy(blockfp.mxfp4_values(edge_data, edge_scale))
    got_edge = dequant_mxfp4(edge_data, edge_scale, device=dev)
    assert torch.equal(got_edge.cpu().view(torch.int32), expected.view(torch.int32))
    assert dequant_mxfp4(data[:0], scale[:0], device=dev).shape == (0, N, K)

    # Planted-fault control: 1-bit flip MUST break torch.equal
    bad_data = data.copy()
    bad_data[0, 0, 0] ^= 0x01
    assert not torch.equal(dequant_mxfp4(bad_data, scale, device=dev).cpu(), ref_f32)

    # Refusal guards: 0xFF scale, FP32 overflow (6 * 2^127), incompatible shape
    sc_nan = scale.copy()
    sc_nan[1, 0, 0] = 255
    with pytest.raises(BlockFPError, match="0xFF"):
        dequant_mxfp4(data, sc_nan, device=dev)

    with pytest.raises(BlockFPError, match="non-finite"):
        dequant_mxfp4(np.full((16, 16), 0x77, dtype=np.uint8), np.full((16, 1), 254, dtype=np.uint8), device=dev)

    with pytest.raises(BlockFPError, match="incompatible"):
        dequant_mxfp4(data, np.zeros((E, N, K // 32 + 1), dtype=np.uint8), device=dev)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")),
])
def test_shared_nvfp4_bit_exact_and_controls(device):
    dev = torch.device(device)
    rng = np.random.default_rng(102)
    E, N, K = 5, 32, 64
    finite_e4 = _all_finite_u8(blockfp.E4M3)
    data = rng.integers(0, 256, size=(E, N, K // 2), dtype=np.uint8)
    data[0, :8, :] = np.arange(256, dtype=np.uint8).reshape(8, 32)
    scale = rng.choice(finite_e4, size=(E, N, K // 16)).astype(np.uint8)
    # Include subnormals and negative E4M3 scales explicitly
    scale[0, 0, :] = np.array([0x00, 0x01, 0x07, 0x81], dtype=np.uint8)
    ts_vec = np.array([0.0, 1.25e-3, 0.375, 2.5, 17.125], dtype=np.float32)

    ref_f32 = torch.stack([torch.from_numpy(blockfp.nvfp4_values(data[e], scale[e], float(ts_vec[e]))) for e in range(E)])
    got_3d = dequant_nvfp4(data, scale, ts_vec, device=dev)
    got_batch = dequant_nvfp4_batch(
        [data[e] for e in range(E)],
        [scale[e] for e in range(E)],
        ts_vec,
        device=dev,
    )
    for got in (got_3d, got_batch):
        assert torch.equal(got.cpu().view(torch.int32), ref_f32.view(torch.int32))
    got_bf = dequant_nvfp4(data, scale, ts_vec, device=dev, dtype=torch.bfloat16)
    assert torch.equal(got_bf.cpu().view(torch.int16), ref_f32.to(torch.bfloat16).view(torch.int16))
    got_2d = dequant_nvfp4(data[2], scale[2], float(ts_vec[2]), device=dev)
    assert torch.equal(got_2d.cpu().view(torch.int32), ref_f32[2].view(torch.int32))

    tensor_scale = torch.tensor(ts_vec, device=dev, requires_grad=True)
    unscaled = torch.from_numpy(np.stack([blockfp.nvfp4_values(d, s, 1.0) for d, s in zip(data, scale)])).to(dev)
    ref = unscaled.reshape(E, N, K // 16, 16) * tensor_scale.reshape(E, 1, 1, 1)
    want_grad = torch.autograd.grad(ref.sum(), tensor_scale)[0]
    got_grad = torch.autograd.grad(dequant_nvfp4(data, scale, tensor_scale, device=dev).sum(), tensor_scale)[0]
    assert torch.equal(got_grad, want_grad)

    # Planted-fault control: corrupting a single scale byte MUST break torch.equal
    bad_sc = scale.copy()
    bad_sc[2, 1, 0] = 0x38 if bad_sc[2, 1, 0] != 0x38 else 0x40
    assert not torch.equal(dequant_nvfp4(data, bad_sc, ts_vec, device=dev).cpu(), ref_f32)

    # Refusal guards: E4M3 NaN (0x7F and 0xFF), bad tensor_scale (None, negative, NaN, Inf), overflow, bad shape
    for nan_byte in (0x7F, 0xFF):
        sc_nan = scale.copy()
        sc_nan[0, 0, 0] = nan_byte
        with pytest.raises(BlockFPError, match="E4M3 NaN"):
            dequant_nvfp4(data, sc_nan, ts_vec, device=dev)

    for bad_ts in (None, -0.5, float("nan"), float("inf")):
        with pytest.raises(BlockFPError, match="tensor_scale"):
            dequant_nvfp4(data[0], scale[0], bad_ts, device=dev)

    # 6.0 * 448.0 * 1e37 overflows FP32 -> must refuse
    with pytest.raises(BlockFPError, match="non-finite"):
        dequant_nvfp4(
            np.full((16, 8), 0x77, dtype=np.uint8),
            np.full((16, 1), 0x7E, dtype=np.uint8),
            1e37,
            device=dev,
        )

    with pytest.raises(BlockFPError, match="incompatible"):
        dequant_nvfp4(data, np.zeros((E, N, K // 16 + 1), dtype=np.uint8), ts_vec, device=dev)


@pytest.mark.parametrize("elem", ["E4M3", "E5M2"])
def test_shared_mxfp8_bit_exact_and_controls(elem: str):
    dev = _dev()
    rng = np.random.default_rng(103 if elem == "E4M3" else 104)
    E, N, K = 4, 32, 64
    finite_u8 = _all_finite_u8(blockfp.ELEM[elem])
    data = rng.choice(finite_u8, size=(E, N, K)).astype(np.uint8)
    # Include every finite code point in expert 0
    data[0].reshape(-1)[: len(finite_u8)] = finite_u8
    scale = rng.integers(118, 136, size=(E, N, K // 32), dtype=np.uint8)

    ref_f32 = torch.stack([torch.from_numpy(blockfp.mxfp8_values(data[e], scale[e], elem)) for e in range(E)])
    for target_dev in ({dev, torch.device("cpu")}):
        got = dequant_mxfp8(data, scale, elem=elem, device=target_dev)
        got_batch = dequant_mxfp8_batch([data[e] for e in range(E)], [scale[e] for e in range(E)], elem=elem, device=target_dev)
        assert torch.equal(got.cpu(), ref_f32)
        assert torch.equal(got_batch.cpu(), ref_f32)
        assert torch.equal(got.cpu().view(torch.int32), ref_f32.view(torch.int32))
        got_bf = dequant_mxfp8(data, scale, elem=elem, device=target_dev, dtype=torch.bfloat16)
        assert torch.equal(got_bf.cpu(), ref_f32.to(torch.bfloat16))

    # Planted-fault control
    bad_d = data.copy()
    bad_d[1, 0, 0] = finite_u8[0] if bad_d[1, 0, 0] != finite_u8[0] else finite_u8[1]
    assert not torch.equal(dequant_mxfp8(bad_d, scale, elem=elem, device=dev).cpu(), ref_f32)

    # Refusal guards: 0xFF E8M0 scale, NaN/Inf element byte, FP32 overflow, bad elem, bad shape
    sc_nan = scale.copy()
    sc_nan[0, 0, 0] = 255
    with pytest.raises(BlockFPError, match="0xFF"):
        dequant_mxfp8(data, sc_nan, elem=elem, device=dev)

    bad_elem_byte = 0x7F if elem == "E4M3" else 0x7C
    d_nan = data.copy()
    d_nan[0, 0, 0] = bad_elem_byte
    with pytest.raises(BlockFPError, match="NaN / infinity"):
        dequant_mxfp8(d_nan, scale, elem=elem, device=dev)

    max_elem_byte = 0x7E if elem == "E4M3" else 0x7B  # 448.0 / 57344.0
    with pytest.raises(BlockFPError, match="non-finite"):
        dequant_mxfp8(
            np.full((16, 32), max_elem_byte, dtype=np.uint8),
            np.full((16, 1), 254, dtype=np.uint8),
            elem=elem,
            device=dev,
        )

    with pytest.raises(BlockFPError, match="unknown elem"):
        dequant_mxfp8(data, scale, elem="E3M4", device=dev)

    with pytest.raises(BlockFPError, match="incompatible"):
        dequant_mxfp8(data, np.zeros((E, N, K // 32 + 1), dtype=np.uint8), elem=elem, device=dev)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")),
])
def test_shared_fp8_2d_and_f32_bit_exact_and_controls(device, monkeypatch):
    dev = torch.device(device)
    monkeypatch.setattr(blockfp_gpu, "_PARTIAL_BLOCK_MIN_ELEMS", 0)
    rng = np.random.default_rng(105)
    finite_e4 = _all_finite_u8(blockfp.E4M3)

    # Cover exact blocks, every combination of partial edges, and a single partial block.
    bs = (32, 32)
    for shape in ((64, 96), (50, 96), (64, 80), (50, 80), (19, 23)):
        N, K = shape
        br, bc = bs
        sr, sc = (N + br - 1) // br, (K + bc - 1) // bc
        d = rng.choice(finite_e4, size=(N, K)).astype(np.uint8)
        s = rng.integers(120, 134, size=(sr, sc), dtype=np.uint8)
        ref = torch.from_numpy(blockfp.fp8_e8m0_2d_values(d, s, "E4M3", block_size=bs))
        got = dequant_fp8_e8m0_2d(d, s, "E4M3", block_size=bs, device=dev)
        assert torch.equal(got.cpu().view(torch.int32), ref.view(torch.int32))
        # 3D batched with per-expert 2D scales
        d3 = rng.choice(finite_e4, size=(3, N, K)).astype(np.uint8)
        s3 = rng.integers(120, 134, size=(3, sr, sc), dtype=np.uint8)
        ref3 = torch.stack([torch.from_numpy(blockfp.fp8_e8m0_2d_values(d3[e], s3[e], "E4M3", block_size=bs)) for e in range(3)])
        got3 = dequant_fp8_e8m0_2d(d3, s3, "E4M3", block_size=bs, device=dev)
        assert torch.equal(got3.cpu().view(torch.int32), ref3.view(torch.int32))
        shared = dequant_fp8_e8m0_2d(d3, s, "E4M3", block_size=bs, device=dev)
        shared_ref = torch.stack([torch.from_numpy(blockfp.fp8_e8m0_2d_values(x, s, "E4M3", block_size=bs)) for x in d3])
        assert torch.equal(shared.cpu().view(torch.int32), shared_ref.view(torch.int32))

    # Planted-fault control for fp8_e8m0_2d
    d_ok = np.full((32, 32), 0x38, dtype=np.uint8)
    with pytest.raises(BlockFPError, match="0xFF"):
        dequant_fp8_e8m0_2d(d_ok, np.array([[255]], dtype=np.uint8), "E4M3", block_size=(32, 32), device=dev)

    # 2. fp8_f32: scalar, per-row, 2D block (exact + partial edge), F32 / F16 / BF16 scale dtypes
    N, K = 50, 80
    d = rng.choice(finite_e4, size=(N, K)).astype(np.uint8)
    for scale_dtype in ("F32", "F16", "BF16"):
        if scale_dtype == "F32":
            sc_2d = rng.uniform(0.1, 2.0, size=(2, 3)).astype(np.float32)
            sc_row = rng.uniform(0.1, 2.0, size=(N,)).astype(np.float32)
            sc_sca = np.array([0.75], dtype=np.float32)
        elif scale_dtype == "F16":
            sc_2d = rng.uniform(0.1, 2.0, size=(2, 3)).astype(np.float16)
            sc_row = rng.uniform(0.1, 2.0, size=(N,)).astype(np.float16)
            sc_sca = np.array([0.75], dtype=np.float16)
        else:
            sc_2d = torch.from_numpy(rng.uniform(0.1, 2.0, size=(2, 3)).astype(np.float32)).to(torch.bfloat16).view(torch.uint16).numpy()
            sc_row = torch.from_numpy(rng.uniform(0.1, 2.0, size=(N,)).astype(np.float32)).to(torch.bfloat16).view(torch.uint16).numpy()
            sc_sca = torch.tensor([0.75], dtype=torch.bfloat16).view(torch.uint16).numpy()

        for sc_arr, bs in ((sc_2d, (32, 32)), (sc_row, None), (sc_sca, None)):
            ref = torch.from_numpy(blockfp.fp8_f32_values(d, sc_arr, "E4M3", scale_dtype=scale_dtype, block_size=bs))
            got = dequant_fp8_f32(d, sc_arr, "E4M3", scale_dtype=scale_dtype, block_size=bs, device=dev)
            assert torch.equal(got.cpu().view(torch.int32), ref.view(torch.int32))

    # Planted-fault control for fp8_f32: NaN scale MUST raise
    with pytest.raises(BlockFPError, match="non-finite"):
        dequant_fp8_f32(d, np.array([np.nan], dtype=np.float32), "E4M3", device=dev)

    # Check scale gradients for both full and partial blocks.
    scale_with_grad = torch.ones((2, 3), dtype=torch.float32, device=dev, requires_grad=True)
    fp8_ones = np.full((50, 80), 0x38, dtype=np.uint8)
    out = dequant_fp8_f32(fp8_ones, scale_with_grad, block_size=(32, 32), device=dev)
    grad = torch.autograd.grad(out.sum(), scale_with_grad)[0]
    assert torch.equal(grad.cpu(), torch.tensor([[1024., 1024., 512.], [576., 576., 288.]]))


def test_packed_blockfp_offload_and_composition():
    """PackedBlockFP supports CPU-offload chunking, row_order, transpose, stack_experts, and concat_rows bit-identically."""
    dev = _dev()
    rng = np.random.default_rng(106)
    E, I, D = 6, 32, 64
    finite_e4 = _all_finite_u8(blockfp.E4M3)

    # Per-expert NVFP4 gate + up stacked & concatenated lazily
    g_items, u_items = [], []
    ref_gu = []
    for e in range(E):
        gd = rng.integers(0, 256, size=(I, D // 2), dtype=np.uint8)
        gs = rng.choice(finite_e4, size=(I, D // 16)).astype(np.uint8)
        gt = float(np.float32(0.25 + 0.1 * e))
        ud = rng.integers(0, 256, size=(I, D // 2), dtype=np.uint8)
        us = rng.choice(finite_e4, size=(I, D // 16)).astype(np.uint8)
        ut = float(np.float32(0.5 + 0.1 * e))
        g_items.append(PackedBlockFP("nvfp4", (I, D), gd, gs, tensor_scale=gt))
        u_items.append(PackedBlockFP("nvfp4", (I, D), ud, us, tensor_scale=ut))
        ref_gu.append(
            torch.cat(
                [
                    torch.from_numpy(blockfp.nvfp4_values(gd, gs, gt)),
                    torch.from_numpy(blockfp.nvfp4_values(ud, us, ut)),
                ],
                dim=0,
            )
        )
    ref_t = torch.stack(ref_gu, dim=0).to(torch.bfloat16)

    packed_gu = PackedBlockFP.concat_rows(PackedBlockFP.stack_experts(g_items), PackedBlockFP.stack_experts(u_items))
    assert packed_gu.shape == (E, 2 * I, D)
    # Compact host footprint: 4.5 bpw vs 32 bpw FP32 (> 6x smaller)
    assert packed_gu.nbytes < (E * 2 * I * D * 4) // 6

    # GPU path
    got_gpu = packed_gu.dequant_to(dev, torch.bfloat16, chunk=2)
    assert torch.equal(got_gpu.cpu(), ref_t)

    # --offload-experts style: destination CPU, compute on GPU chunk-by-chunk
    got_offload_gpu = packed_gu.dequant_to("cpu", torch.bfloat16, compute_device=dev, chunk=2)
    assert got_offload_gpu.device.type == "cpu"
    assert torch.equal(got_offload_gpu, ref_t)

    # Pure CPU offload chunking
    got_offload_cpu = packed_gu.dequant_to("cpu", torch.bfloat16, compute_device="cpu", chunk=2)
    assert torch.equal(got_offload_cpu, ref_t)

    # Deferred row_order (interleaved) + transpose
    order = blockfp.gate_up_order(2 * I, "interleaved")
    got_ro = packed_gu.with_row_order(order).with_transpose().dequant_to(dev, torch.bfloat16, chunk=2)
    ref_ro = ref_t[:, torch.from_numpy(order)].transpose(-2, -1).contiguous()
    assert torch.equal(got_ro.cpu(), ref_ro)

    # materialize_tensor handles both PackedBlockFP and plain torch.Tensor
    assert torch.equal(materialize_tensor(packed_gu, dev, torch.bfloat16).cpu(), ref_t)
    plain = torch.randn(4, 4, dtype=torch.float32)
    assert torch.equal(materialize_tensor(plain, dev, torch.bfloat16).cpu(), plain.to(torch.bfloat16))


# ---------------------------------------------------------------------------------------------------- 2. End-to-End Family Wiring
def _pack_mxfp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    arr = w.detach().cpu().float().numpy()
    orig_shape = arr.shape
    N_flat = int(np.prod(orig_shape[:-1]))
    K = orig_shape[-1]
    assert K % 32 == 0
    x = arr.reshape(N_flat, K // 32, 32)
    amax = np.maximum(np.abs(x).max(axis=-1), 1e-30)
    exp = np.clip(np.ceil(np.log2(amax / 448.0)).astype(np.int32), -126, 127)
    sc = (exp + 127).astype(np.uint8)
    q = torch.from_numpy((x / np.ldexp(np.float32(1.0), exp)[:, :, None]).reshape(orig_shape)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, torch.from_numpy(sc.reshape(*orig_shape[:-1], K // 32))


def _pack_nvfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack float [E, N, K] (K % 16 == 0) into Inkling-2 NVFP4 (U8, F8_E4M3 scale, F32 amax [E], F32 denom [1])."""
    arr = w.detach().cpu().float().numpy()
    E, N, K = arr.shape
    assert K % 16 == 0
    denom = np.array([448.0 * 6.0], dtype=np.float32)
    amax = np.maximum(np.abs(arr).max(axis=(1, 2)), 1e-6).astype(np.float32)
    ts = (amax / denom[0]).astype(np.float32)
    e2m1 = blockfp.E2M1.astype(np.float32)
    fp4_all = np.empty((E, N, K // 2), dtype=np.uint8)
    sc_all = np.empty((E, N, K // 16), dtype=np.uint8)
    for e in range(E):
        x = arr[e].reshape(N, K // 16, 16)
        blk_max = np.maximum(np.abs(x).max(axis=-1), 1e-30)
        sc_f = np.clip(blk_max / (6.0 * ts[e]), 2.0 ** -9, 448.0).astype(np.float32)
        sc_fp8 = torch.from_numpy(sc_f).to(torch.float8_e4m3fn)
        sc_u8 = sc_fp8.view(torch.uint8).numpy()
        sc_dec = blockfp.E4M3[sc_u8]
        q = x / (sc_dec[:, :, None] * ts[e])
        idx = np.argmin(np.abs(q[..., None] - e2m1[None, None, None, :]), axis=-1).astype(np.uint8).reshape(N, K)
        fp4_all[e] = (idx[:, 0::2] | (idx[:, 1::2] << 4)).astype(np.uint8)
        sc_all[e] = sc_u8
    return (
        torch.from_numpy(fp4_all),
        torch.from_numpy(sc_all).view(torch.float8_e4m3fn),
        torch.from_numpy(amax),
        torch.from_numpy(denom),
    )


@pytest.mark.parametrize("mode", ["mxfp4", "mxfp8"])
def test_ergo_packed_read_build_layer_exact(tmp_path: Path, mode: str):
    """ErgoArch stages MXFP4 & MXFP8 experts compactly in read_layer and matches BlockSource bit-for-bit in build_layer."""
    from fitq.convert.families import load_arch
    from tests.test_ergo_family import _make_synthetic_ergo_dir

    dev = _dev()
    mdir = _make_synthetic_ergo_dir(tmp_path / f"ergo_{mode}", mxfp4=(mode == "mxfp4"), n_layers=2, seed=77)
    if mode == "mxfp8":
        # Re-encode layer 1 routed experts as MXFP8 in-place
        from safetensors.torch import load_file
        tensors = load_file(str(mdir / "model.safetensors"))
        up_t = tensors["layers.1.feed_forward.up_proj"].transpose(-2, -1).contiguous()
        dn_t = tensors["layers.1.feed_forward.down_proj"].transpose(-2, -1).contiguous()
        up_q, up_s = _pack_mxfp8(up_t)
        dn_q, dn_s = _pack_mxfp8(dn_t)
        tensors["layers.1.feed_forward.up_proj"] = up_q
        tensors["layers.1.feed_forward.up_proj_scale"] = up_s
        tensors["layers.1.feed_forward.down_proj"] = dn_q
        tensors["layers.1.feed_forward.down_proj_scale"] = dn_s
        save_file(tensors, str(mdir / "model.safetensors"))

    arch = load_arch(mdir, device=dev, dtype=torch.bfloat16)
    raw = arch.read_layer(1)
    assert isinstance(raw["feed_forward.experts.gate_up_proj"], PackedBlockFP)
    assert isinstance(raw["feed_forward.experts.down_proj"], PackedBlockFP)
    assert raw["feed_forward.experts.gate_up_proj"].kind == mode
    assert raw["feed_forward.experts.down_proj"].kind == mode

    # Build twice to verify raw is NOT mutated
    lay1 = arch.build_layer(1, raw)
    lay2 = arch.build_layer(1, raw)
    assert torch.equal(lay1.feed_forward.experts.gate_up_proj, lay2.feed_forward.experts.gate_up_proj)
    assert torch.equal(lay1.feed_forward.experts.down_proj, lay2.feed_forward.experts.down_proj)

    # Bit-exact vs CPU BlockSource.all_values()
    ref_up = torch.from_numpy(arch.ck.blockfp("layers.1.feed_forward.up_proj").all_values()).to(device=dev, dtype=torch.bfloat16)
    ref_dn = torch.from_numpy(arch.ck.blockfp("layers.1.feed_forward.down_proj").all_values()).to(device=dev, dtype=torch.bfloat16)
    assert torch.equal(lay1.feed_forward.experts.gate_up_proj, ref_up)
    assert torch.equal(lay1.feed_forward.experts.down_proj, ref_dn)


@pytest.mark.parametrize("kind", ["nvfp4", "mxfp8"])
def test_inkling2_small_packed_read_build_layer_exact(tmp_path: Path, kind: str):
    """Inkling2SmallArch / Inkling2LoopArch keep NVFP4 & MXFP8 experts compact (with interleaved w13 row_order) and match CPU bit-for-bit."""
    from fitq.convert.ckpt import Checkpoint
    from fitq.convert.families.inkling2 import Inkling2SmallArch

    dev = _dev()
    E, I, D = 6, 32, 64
    mdir = tmp_path / f"ink2_small_{kind}"
    mdir.mkdir()
    g = torch.Generator().manual_seed(91 if kind == "nvfp4" else 92)
    w13_f = torch.randn(E, 2 * I, D, generator=g) * 0.1
    w2_f = torch.randn(E, D, I, generator=g) * 0.1

    tensors: dict[str, torch.Tensor] = {
        "model.llm.layers.0.attn_norm.weight": torch.ones(D, dtype=torch.bfloat16),
    }
    p = "model.llm.layers.0.mlp.experts."
    if kind == "nvfp4":
        d13, s13, a13, dn13 = _pack_nvfp4(w13_f)
        d2, s2, a2, dn2 = _pack_nvfp4(w2_f)
        tensors.update({
            p + "w13_weight": d13,
            p + "w13_weight_scale": s13,
            p + "w13_weight_amax": a13,
            p + "w13_weight_outer_scale_denominator": dn13,
            p + "w2_weight": d2,
            p + "w2_weight_scale": s2,
            p + "w2_weight_amax": a2,
            p + "w2_weight_outer_scale_denominator": dn2,
        })
        qcfg = {
            "moe": {
                "parameter_groups": [
                    {
                        "weight_transform": "nvfp4_nearest",
                        "weight_scale_format": "amax_denominator",
                        "tensors": [p + "w13_weight", p + "w2_weight"],
                    }
                ]
            }
        }
    else:
        d13, s13 = _pack_mxfp8(w13_f)
        d2, s2 = _pack_mxfp8(w2_f)
        tensors.update({
            p + "w13_weight": d13,
            p + "w13_weight_scale": s13,
            p + "w2_weight": d2,
            p + "w2_weight_scale": s2,
        })
        qcfg = {
            "moe": {
                "parameter_groups": [
                    {
                        "weight_transform": "mxfp8_nearest",
                        "tensors": [p + "w13_weight", p + "w2_weight"],
                    }
                ]
            }
        }
    (mdir / "hf_quant_config.json").write_text(json.dumps(qcfg))
    save_file(tensors, str(mdir / "model.safetensors"))

    class _DeinterleaveOp:
        def convert(self, d, **_kw):
            k, v = next(iter(d.items()))
            order = torch.from_numpy(blockfp.gate_up_order(v.shape[1], "interleaved"))
            return {k: v[:, order].contiguous()}

    class _ScaleOp:
        """Non-permutation converter (planted control: must NOT be treated as a pure row permutation)."""
        def convert(self, d, **_kw):
            k, v = next(iter(d.items()))
            return {k: v * 2.0}

    cv_interleave = SimpleNamespace(
        source_patterns=[r"w13_weight$"],
        target_patterns=["gate_up_proj"],
        operations=[_DeinterleaveOp()],
    )
    cv_scale = SimpleNamespace(
        source_patterns=[r"w2_weight$"],
        target_patterns=["down_proj"],
        operations=[_ScaleOp()],
    )

    class _MiniInklingLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_norm = nn.Module()
            self.attn_norm.weight = nn.Parameter(torch.empty(D))
            self.mlp = nn.Module()
            self.mlp.experts = nn.Module()
            self.mlp.experts.gate_up_proj = nn.Parameter(torch.empty(E, 2 * I, D))
            self.mlp.experts.down_proj = nn.Parameter(torch.empty(E, D, I))

    arch = Inkling2SmallArch.__new__(Inkling2SmallArch)
    arch.path = mdir
    arch.dev = dev
    arch.dtype = torch.bfloat16
    arch.ck = Checkpoint(mdir)
    arch.tc = SimpleNamespace(intermediate_size=I)
    arch.keep_fp32 = ()
    arch.st = SimpleNamespace(arch={"experts": {"module": "mlp.experts", "router": "mlp.gate"}, "routers": {}})
    arch.layer_src = {
        0: {
            "attn_norm.weight": ["model.llm.layers.0.attn_norm.weight"],
            "mlp.experts.gate_up_proj": [p + "w13_weight"],
            "mlp.experts.down_proj": [p + "w2_weight"],
        }
    }
    arch.conv_of = {p + "w13_weight": cv_interleave}
    arch.new_layer = lambda l: _MiniInklingLayer()
    arch.experts = lambda mod: None
    arch.read_pool = None

    raw = arch.read_layer(0)
    assert isinstance(raw["mlp.experts.gate_up_proj"], PackedBlockFP)
    assert isinstance(raw["mlp.experts.down_proj"], PackedBlockFP)
    assert raw["mlp.experts.gate_up_proj"].kind == kind
    assert raw["mlp.experts.down_proj"].kind == kind
    assert raw["mlp.experts.gate_up_proj"].row_order is not None

    lay = arch.build_layer(0, raw)
    lay_again = arch.build_layer(0, raw)
    assert torch.equal(lay.mlp.experts.gate_up_proj, lay_again.mlp.experts.gate_up_proj)
    assert torch.equal(lay.mlp.experts.down_proj, lay_again.mlp.experts.down_proj)

    # Bit-exact vs BlockSource CPU values + gate_up_order("interleaved")
    src13 = arch.ck.blockfp(p + "w13_weight")
    src2 = arch.ck.blockfp(p + "w2_weight")
    ro = blockfp.gate_up_order(2 * I, "interleaved")
    ref13 = torch.stack([torch.from_numpy(src13.values(e, rows=ro)) for e in range(E)]).to(device=dev, dtype=torch.bfloat16)
    ref2 = torch.stack([torch.from_numpy(src2.values(e)) for e in range(E)]).to(device=dev, dtype=torch.bfloat16)
    assert torch.equal(lay.mlp.experts.gate_up_proj, ref13)
    assert torch.equal(lay.mlp.experts.down_proj, ref2)

    # Planted control: non-permutation converter (ScaleOp) MUST NOT bypass _convert()!
    arch.conv_of = {p + "w2_weight": cv_scale}
    out_scaled = arch._tensor_of([p + "w2_weight"], allow_packed=True)
    assert isinstance(out_scaled, torch.Tensor)
    ref2_f32 = torch.from_numpy(src2.all_values()) * 2.0
    assert torch.equal(out_scaled, ref2_f32)


def test_deepseek_v41_shared_helper_mxfp4_and_fp8_2d_exact(tmp_path: Path):
    """DeepSeekV41Arch uses the shared GPU-LUT helper for both MXFP4 experts and 2D FP8 dense/MLA/shared weights."""
    from fitq.convert.families import load_arch
    from tests.test_deepseek_v41_family import _make_synthetic_dsv41_dir

    dev = _dev()
    mdir = _make_synthetic_dsv41_dir(tmp_path / "dsv41_shared", quantized_src=True, seed=31)
    arch = load_arch(mdir, device=dev, dtype=torch.bfloat16)

    raw = arch.read_layer(0)
    assert "_mxfp4_experts" in raw
    # Dense/MLA/shared 2D FP8 weights are also staged compactly as PackedBlockFP
    assert isinstance(raw["attn.wq_a.weight"], PackedBlockFP)
    assert raw["attn.wq_a.weight"].kind == "fp8_e8m0_2d"
    assert isinstance(raw["ffn.shared_experts.w1.weight"], PackedBlockFP)

    layer = arch.build_layer(0, raw)
    for k in ("attn.wq_a.weight", "attn.wq_b.weight", "attn.wo_a.weight", "ffn.shared_experts.w1.weight"):
        ref = torch.from_numpy(arch.ck.blockfp("layers.0." + k).all_values()).to(device=dev, dtype=torch.bfloat16)
        got = dict(layer.named_parameters())[k]
        assert torch.equal(got, ref), f"mismatch on {k}"

    # Routed MXFP4 experts bit-exact
    mx = raw["_mxfp4_experts"]
    E = len(mx["w2"])
    gu_ref = torch.stack(
        [
            torch.cat(
                [torch.from_numpy(blockfp.mxfp4_values(*mx["w1"][e])), torch.from_numpy(blockfp.mxfp4_values(*mx["w3"][e]))],
                dim=0,
            )
            for e in range(E)
        ]
    ).to(device=dev, dtype=torch.bfloat16)
    dn_ref = torch.stack([torch.from_numpy(blockfp.mxfp4_values(*mx["w2"][e])) for e in range(E)]).to(
        device=dev, dtype=torch.bfloat16
    )
    assert torch.equal(layer.ffn.experts.gate_up_proj, gu_ref)
    assert torch.equal(layer.ffn.experts.down_proj, dn_ref)


def test_decoder_arch_per_expert_and_glm5n_fill_exact(tmp_path: Path):
    """DecoderArch.read_layer + Qwen35Arch.build_layer + Glm5NextArch._fill handle per-expert & fused PackedBlockFP bit-exact."""
    from fitq.convert.families import DecoderArch
    from fitq.convert.ckpt import Checkpoint
    from fitq.convert.families.glm5n import Glm5NextArch
    from tests.test_ergo_family import _pack_mxfp4

    dev = _dev()
    E, I, D = 4, 32, 64
    mdir = tmp_path / "dec_per_exp"
    mdir.mkdir()
    g = torch.Generator().manual_seed(55)
    tensors: dict[str, torch.Tensor] = {}
    p = "model.layers.0."
    for e in range(E):
        for proj, shape in (("gate_proj", (I, D)), ("up_proj", (I, D)), ("down_proj", (D, I))):
            w = torch.randn(*shape, generator=g) * 0.1
            q, s = _pack_mxfp4(w)
            tensors[f"{p}mlp.experts.{e}.{proj}.weight"] = q
            tensors[f"{p}mlp.experts.{e}.{proj}.weight_scale"] = s
    # Also include a 2D FP8 dense weight
    w_attn = torch.randn(D, D, generator=g) * 0.1
    qa, sa = _pack_mxfp8(w_attn)
    tensors[f"{p}self_attn.q_proj.weight"] = qa
    tensors[f"{p}self_attn.q_proj.weight_scale"] = sa
    save_file(tensors, str(mdir / "model.safetensors"))

    class _MiniDecLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(D, D, bias=False)
            self.mlp = nn.Module()
            self.mlp.experts = nn.Module()
            self.mlp.experts.gate_up_proj = nn.Parameter(torch.empty(E, 2 * I, D))
            self.mlp.experts.down_proj = nn.Parameter(torch.empty(E, D, I))

    arch = DecoderArch.__new__(DecoderArch)
    arch.path = mdir
    arch.dev = dev
    arch.dtype = torch.bfloat16
    arch.ck = Checkpoint(mdir)
    arch.read_pool = None
    arch.st = SimpleNamespace(
        layer_prefix=lambda l: f"model.layers.{l}.",
        arch={
            "checkpoint_renames": {},
            "checkpoint_concat": {},
            "experts": {"module": "mlp.experts", "router": "mlp.gate", "layout": "per_expert_checkpoint"},
            "routers": {},
        },
    )
    arch.new_layer = lambda l: _MiniDecLayer()
    arch.experts = lambda mod: None

    raw = arch.read_layer(0)
    assert isinstance(raw["mlp.experts.gate_up_proj"], PackedBlockFP)
    assert isinstance(raw["mlp.experts.down_proj"], PackedBlockFP)
    assert isinstance(raw["self_attn.q_proj.weight"], PackedBlockFP)

    lay = arch.build_layer(0, raw)
    ref_gu = torch.stack(
        [
            torch.cat(
                [
                    torch.from_numpy(arch.ck.blockfp(f"{p}mlp.experts.{e}.gate_proj.weight").all_values()),
                    torch.from_numpy(arch.ck.blockfp(f"{p}mlp.experts.{e}.up_proj.weight").all_values()),
                ],
                dim=0,
            )
            for e in range(E)
        ]
    ).to(device=dev, dtype=torch.bfloat16)
    ref_dn = torch.stack(
        [torch.from_numpy(arch.ck.blockfp(f"{p}mlp.experts.{e}.down_proj.weight").all_values()) for e in range(E)]
    ).to(device=dev, dtype=torch.bfloat16)
    ref_q = torch.from_numpy(arch.ck.blockfp(f"{p}self_attn.q_proj.weight").all_values()).to(device=dev, dtype=torch.bfloat16)
    assert torch.equal(lay.mlp.experts.gate_up_proj, ref_gu)
    assert torch.equal(lay.mlp.experts.down_proj, ref_dn)
    assert torch.equal(lay.self_attn.q_proj.weight, ref_q)

    # Glm5NextArch._fill with fp32-kept param + PackedBlockFP
    g_arch = Glm5NextArch.__new__(Glm5NextArch)
    g_arch.dev = dev
    g_arch.dtype = torch.bfloat16
    g_arch.keep_fp32 = ("q_proj",)
    g_arch.experts = lambda mod: None
    with torch.device("meta"):
        g_lay = _MiniDecLayer()
    g_lay = g_arch._fill(g_lay, raw, "layer 0")
    assert g_lay.self_attn.q_proj.weight.dtype == torch.float32
    assert torch.equal(
        g_lay.self_attn.q_proj.weight.cpu(),
        torch.from_numpy(arch.ck.blockfp(f"{p}self_attn.q_proj.weight").all_values()),
    )
    assert torch.equal(g_lay.mlp.experts.gate_up_proj, ref_gu)
    assert torch.equal(g_lay.mlp.experts.down_proj, ref_dn)
