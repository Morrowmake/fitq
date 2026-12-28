# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Shared packed host-staging and GPU-LUT dequantization for block-scaled FP4/FP8 checkpoints.

Keeps block-scaled weights compact in host RAM during ``read_layer()`` (~4.25-8.25 bpw instead of
32 bpw FP32) and dequantizes chunk-by-chunk directly onto the target device/dtype during
``build_layer()``. Supports all built-in FITQ block-FP checkpoint formats:

  - ``mxfp4`` (alias ``fp4_e8m0``): E2M1 16-entry LUT + E8M0 (1x32) scale
  - ``nvfp4``: E2M1 16-entry LUT + FP8 E4M3 (1x16) block scale + per-tensor FP32 global scale
  - ``mxfp8``: FP8 E4M3 / E5M2 256-entry LUT + E8M0 (1x32) scale
  - ``fp8_e8m0_2d``: FP8 E4M3 / E5M2 256-entry LUT + 2D block E8M0 scale
  - ``fp8_f32``: FP8 E4M3 / E5M2 256-entry LUT + F32/F16/BF16 scalar, per-row, or 2D block scale

Bit-exact to ``fitq.format.blockfp`` CPU references with full refusal guards (NaN scales,
non-finite elements, FP32 overflow, incompatible shapes) and automatic CPU fallback when
``device.type != "cuda"``.

Original packed MXFP4 host staging + GPU-LUT dequant pattern adapted from mattbelli's Apache-2.0
upstream speedup patch and generalized across all FITQ block-FP formats and model families.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable
import warnings

import numpy as np
import torch

from fitq.format import blockfp
from fitq.format.blockfp import BlockFPError

SUPPORTED_GPU_KINDS = frozenset({"mxfp4", "fp4_e8m0", "nvfp4", "mxfp8", "fp8_e8m0_2d", "fp8_f32"})
DEFAULT_EXPERT_CHUNK = 16
DEFAULT_ROW_CHUNK = 4096
MAX_CHUNK_ELEMS = 256 << 20  # cap temporary FP32 chunk buffer (~1 GiB) for 1T-class layers
_PARTIAL_BLOCK_MIN_ELEMS = 1 << 20

_LUT_LOCK = threading.Lock()
_LUT_CACHE: dict[torch.device, dict[str, torch.Tensor]] = {}
_FILEBACKED_BLOCK_SOURCE: bool = False
_FILEBACKED_ON_RESULT: Callable[[bool], None] | None = None


def set_filebacked_block_source(
    enabled: bool,
    on_result: Callable[[bool], None] | None = None,
) -> tuple[bool, Callable[[bool], None] | None]:
    """Toggle file-backed ``np.memmap`` retention in ``PackedBlockFP.from_block_source``; returns prior state."""
    global _FILEBACKED_BLOCK_SOURCE, _FILEBACKED_ON_RESULT
    prev = (_FILEBACKED_BLOCK_SOURCE, _FILEBACKED_ON_RESULT)
    _FILEBACKED_BLOCK_SOURCE = bool(enabled)
    _FILEBACKED_ON_RESULT = on_result
    return prev


def _from_numpy_ro(a: np.ndarray) -> torch.Tensor:
    if a.flags.writeable:
        return torch.from_numpy(a)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
        return torch.from_numpy(a)


def _canonical_kind(kind: str) -> str:
    return "mxfp4" if kind == "fp4_e8m0" else kind


def _resolve_device(device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def is_packed_blockfp_source(src) -> bool:
    """True when ``src`` (a ``BlockSource``) uses a built-in format supported by ``PackedBlockFP``."""
    return src is not None and getattr(src, "kind", None) in SUPPORTED_GPU_KINDS


def get_luts(device) -> dict[str, torch.Tensor]:
    """Return cached FP32 decode LUTs resident on ``device``."""
    dev = _resolve_device(device)
    with _LUT_LOCK:
        tab = _LUT_CACHE.get(dev)
        if tab is None:
            byte = np.arange(256, dtype=np.uint8)
            e2m1_pair = np.stack((blockfp.E2M1[byte & 15], blockfp.E2M1[byte >> 4]), axis=-1)
            tab = {
                "e2m1": torch.tensor(blockfp.E2M1, dtype=torch.float32, device=dev),
                "e2m1_pair": torch.tensor(e2m1_pair, dtype=torch.float32, device=dev),
                "e8m0": torch.tensor(blockfp.E8M0, dtype=torch.float32, device=dev),
                "E4M3": torch.tensor(blockfp.E4M3, dtype=torch.float32, device=dev),
                "E5M2": torch.tensor(blockfp.E5M2, dtype=torch.float32, device=dev),
            }
            _LUT_CACHE[dev] = tab
        return tab


def _as_u8_tensor(arr, dev: torch.device) -> torch.Tensor:
    non_blocking = dev.type == "cuda"
    if isinstance(arr, torch.Tensor):
        t = arr.contiguous().view(torch.uint8)
        return t.to(device=dev, non_blocking=non_blocking)
    a = np.ascontiguousarray(arr).view(np.uint8)
    return _from_numpy_ro(a).to(device=dev, non_blocking=non_blocking)


def _as_scale_f32_tensor(arr, scale_dtype: str, dev: torch.device) -> torch.Tensor:
    non_blocking = dev.type == "cuda"
    if isinstance(arr, torch.Tensor):
        t = arr.contiguous()
        if scale_dtype == "BF16" and t.dtype == torch.uint16:
            t = t.view(torch.bfloat16)
        return t.to(device=dev, dtype=torch.float32, non_blocking=non_blocking)
    a = np.ascontiguousarray(arr)
    if scale_dtype == "BF16":
        t = _from_numpy_ro(a.view(np.uint16)).view(torch.bfloat16)
        return t.to(device=dev, dtype=torch.float32, non_blocking=non_blocking)
    return _from_numpy_ro(a).to(device=dev, dtype=torch.float32, non_blocking=non_blocking)


def _validate_fp8_elem(kind: str, elem: str | None) -> str:
    if elem not in blockfp.ELEM:
        raise BlockFPError(f"{kind} unknown elem {elem!r}; expected one of {sorted(blockfp.ELEM)}")
    return elem


def _mul_2d_block_torch(
    ev: torch.Tensor,
    sf: torch.Tensor,
    N: int,
    K: int,
    br: int,
    bc: int,
) -> torch.Tensor:
    """Apply block scales to freshly decoded FP32 values."""
    lead = ev.shape[:-2]
    sr, sc = sf.shape[-2], sf.shape[-1]
    if N == sr * br and K == sc * bc:
        out = ev.reshape(*lead, sr, br, sc, bc) * sf.unsqueeze(-2).unsqueeze(-1)
        return out.reshape(*lead, N, K)
    if ev.numel() < _PARTIAL_BLOCK_MIN_ELEMS or (
        torch.is_grad_enabled() and (ev.requires_grad or sf.requires_grad)
    ):
        s_exp = sf.repeat_interleave(br, dim=-2)[..., :N, :].repeat_interleave(bc, dim=-1)[..., :, :K]
        return ev * s_exp

    # Each region has a uniform block shape. Broadcast into views of the
    # decoded buffer so each value is multiplied once, in place.
    full_rows = N - N % br
    full_cols = K - K % bc
    row_ranges = ((0, full_rows, br), (full_rows, N, N - full_rows))
    col_ranges = ((0, full_cols, bc), (full_cols, K, K - full_cols))
    for r0, r1, height in row_ranges:
        if r0 == r1:
            continue
        for c0, c1, width in col_ranges:
            if c0 == c1:
                continue
            shape = (*lead, (r1 - r0) // height, height, (c1 - c0) // width, width)
            scales = sf[..., r0 // br : (r1 + br - 1) // br, c0 // bc : (c1 + bc - 1) // bc]
            values = ev[..., r0:r1, c0:c1].view(shape)
            values.mul_(scales.unsqueeze(-2).unsqueeze(-1))
    return ev


# ---------------------------------------------------------------------------------------------------- Direct Dequant
_CPU_MXFP4_LUTS: tuple[np.ndarray, np.ndarray] | None = None


def _get_cpu_mxfp4_np_luts() -> tuple[np.ndarray, np.ndarray]:
    """Cached 256-entry byte-pair float32 LUT [256, 2] + E8M0 scale LUT [256] for GIL-releasing CPU MXFP4 unpack."""
    global _CPU_MXFP4_LUTS
    if _CPU_MXFP4_LUTS is None:
        luts = get_luts(torch.device("cpu"))
        pair_lut = luts["e2m1_pair"].numpy().copy()
        e8m0_np = luts["e8m0"].numpy().copy()
        _CPU_MXFP4_LUTS = (pair_lut, e8m0_np)
    return _CPU_MXFP4_LUTS


def dequant_mxfp4(
    data,
    scale,
    *,
    device="cuda",
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Bit-exact device dequantization of OCP MXFP4 ``[*lead, N, K/2]`` + E8M0 ``[*lead, N, K/32]``."""
    dev = _resolve_device(device)
    if dev.type == "cpu":
        u_np = data.detach().cpu().numpy() if isinstance(data, torch.Tensor) else np.asarray(data)
        s_np = scale.detach().cpu().numpy() if isinstance(scale, torch.Tensor) else np.asarray(scale)
        u_np = np.ascontiguousarray(u_np, dtype=np.uint8)
        s_np = np.ascontiguousarray(s_np, dtype=np.uint8)
        if u_np.ndim < 2:
            raise BlockFPError(f"mxfp4 expects >=2D packed tensor, got shape {tuple(u_np.shape)}")
        lead = tuple(int(x) for x in u_np.shape[:-1])
        K = 2 * int(u_np.shape[-1])
        if K % 32 != 0 or tuple(int(x) for x in s_np.shape) != (*lead, K // 32):
            raise BlockFPError(
                f"mxfp4 scale shape {tuple(s_np.shape)} incompatible with packed weight shape {tuple(u_np.shape)} "
                f"(logical {(*lead, K)})"
            )
        if bool((s_np == 255).any()):
            raise BlockFPError("mxfp4 scale byte is 0xFF (E8M0 NaN)")
        pair_lut, e8m0_np = _get_cpu_mxfp4_np_luts()
        v = pair_lut[u_np].reshape(*lead, K // 32, 32)
        with np.errstate(over="ignore"):
            v *= e8m0_np[s_np][..., None]
        if bool((s_np >= 253).any()) and not bool(np.isfinite(v).all()):
            raise BlockFPError(f"mxfp4 dequantized weight contains non-finite values for shape {(*lead, K)}")
        out = torch.from_numpy(v.reshape(*lead, K))
        return out.to(dtype) if dtype is not None else out

    luts = get_luts(dev)
    u = _as_u8_tensor(data, dev)
    s = _as_u8_tensor(scale, dev).long()
    if u.ndim < 2:
        raise BlockFPError(f"mxfp4 expects >=2D packed tensor, got shape {tuple(u.shape)}")
    lead = tuple(u.shape[:-1])
    K = 2 * int(u.shape[-1])
    if K % 32 != 0 or tuple(s.shape) != (*lead, K // 32):
        raise BlockFPError(
            f"mxfp4 scale shape {tuple(s.shape)} incompatible with packed weight shape {tuple(u.shape)} "
            f"(logical {(*lead, K)})"
        )
    max_scale = int(s.max().item()) if s.numel() else 0
    if max_scale == 255:
        raise BlockFPError("mxfp4 scale byte is 0xFF (E8M0 NaN)")
    pairs = luts["e2m1_pair"].index_select(0, u.reshape(-1).int())
    v = pairs.reshape(*lead, K // 32, 32)
    v.mul_(luts["e8m0"][s].unsqueeze(-1))
    # For scale bytes <= 252, abs(E2M1) * scale <= 6 * 2**125 fits in FP32.
    if max_scale >= 253 and not bool(torch.isfinite(v).all()):
        raise BlockFPError(f"mxfp4 dequantized weight contains non-finite values for shape {(*lead, K)}")
    out = v.reshape(*lead, K)
    return out.to(dtype) if dtype is not None else out


def dequant_mxfp4_batch(
    data_list: list[np.ndarray],
    scale_list: list[np.ndarray],
    *,
    device="cuda",
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Bit-exact batched GPU/device dequantization of MXFP4 matrices -> ``[B, N, K]``."""
    return dequant_mxfp4(
        np.stack(data_list, axis=0),
        np.stack(scale_list, axis=0),
        device=device,
        dtype=dtype,
    )


def dequant_nvfp4(
    data,
    scale,
    tensor_scale,
    *,
    device="cuda",
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Bit-exact device dequantization of NVFP4 ``[*lead, N, K/2]`` + E4M3 ``[*lead, N, K/16]`` + FP32 tensor_scale."""
    dev = _resolve_device(device)
    luts = get_luts(dev)
    u = _as_u8_tensor(data, dev).long()
    s = _as_u8_tensor(scale, dev).long()
    if u.ndim < 2:
        raise BlockFPError(f"nvfp4 expects >=2D packed tensor, got shape {tuple(u.shape)}")
    lead = tuple(u.shape[:-1])
    K = 2 * int(u.shape[-1])
    if K % 16 != 0 or tuple(s.shape) != (*lead, K // 16):
        raise BlockFPError(
            f"nvfp4 scale shape {tuple(s.shape)} incompatible with packed weight shape {tuple(u.shape)} "
            f"(logical {(*lead, K)})"
        )
    if tensor_scale is None:
        raise BlockFPError("nvfp4 tensor_scale must be a finite fp32 value >= 0 (got None)")
    if isinstance(tensor_scale, torch.Tensor):
        ts_t = tensor_scale.to(device=dev, dtype=torch.float32).reshape(-1)
    else:
        with np.errstate(over="ignore"):
            ts_arr = np.asarray(tensor_scale, dtype=np.float32).reshape(-1)
        ts_t = torch.from_numpy(np.ascontiguousarray(ts_arr)).to(device=dev, dtype=torch.float32, non_blocking=(dev.type == "cuda"))
    if ts_t.numel() == 0 or not bool(torch.isfinite(ts_t).all()) or bool((ts_t < 0).any()):
        raise BlockFPError(f"nvfp4 tensor_scale must be finite fp32 >= 0 (got {tensor_scale!r})")
    if ts_t.numel() == 1:
        ts_b = ts_t.reshape(1)
    elif u.ndim >= 3 and ts_t.numel() == int(u.shape[0]):
        ts_b = ts_t.reshape(int(u.shape[0]), *([1] * u.ndim))
    else:
        raise BlockFPError(
            f"nvfp4 tensor_scale length {ts_t.numel()} incompatible with weight shape {(*lead, K)}"
        )
    if bool(((s & 0x7F) == 0x7F).any()):
        raise BlockFPError("nvfp4 scale byte is 0x7F/0xFF (E4M3 NaN)")
    e2m1, e4m3 = luts["e2m1"], luts["E4M3"]
    # Exact two-step FP32 product order matching blockfp.nvfp4_values
    v = torch.stack((e2m1[u & 15], e2m1[u >> 4]), dim=-1).reshape(*lead, K // 16, 16)
    v = v * e4m3[s].unsqueeze(-1)
    v = v * ts_b
    if not bool(torch.isfinite(v).all()):
        raise BlockFPError(f"nvfp4 dequantized weight contains non-finite values for shape {(*lead, K)}")
    out = v.reshape(*lead, K)
    return out.to(dtype) if dtype is not None else out


def dequant_nvfp4_batch(
    data_list: list[np.ndarray],
    scale_list: list[np.ndarray],
    ts_list: list[float] | np.ndarray,
    *,
    device="cuda",
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Bit-exact batched GPU/device dequantization of NVFP4 matrices -> ``[B, N, K]``."""
    return dequant_nvfp4(
        np.stack(data_list, axis=0),
        np.stack(scale_list, axis=0),
        np.asarray(ts_list, dtype=np.float32),
        device=device,
        dtype=dtype,
    )


def dequant_mxfp8(
    data,
    scale,
    elem: str = "E4M3",
    *,
    device="cuda",
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Bit-exact device dequantization of MXFP8 ``[*lead, N, K]`` + E8M0 ``[*lead, N, K/32]``."""
    elem = _validate_fp8_elem("mxfp8", elem)
    dev = _resolve_device(device)
    luts = get_luts(dev)
    u = _as_u8_tensor(data, dev).long()
    s = _as_u8_tensor(scale, dev).long()
    if u.ndim < 2:
        raise BlockFPError(f"mxfp8 expects >=2D tensor, got shape {tuple(u.shape)}")
    lead = tuple(u.shape[:-1])
    K = int(u.shape[-1])
    if K % 32 != 0 or tuple(s.shape) != (*lead, K // 32):
        raise BlockFPError(
            f"mxfp8 scale shape {tuple(s.shape)} incompatible with weight shape {tuple(u.shape)}"
        )
    if bool((s == 255).any()):
        raise BlockFPError("mxfp8 scale byte is 0xFF (E8M0 NaN)")
    tab, e8m0 = luts[elem], luts["e8m0"]
    ev = tab[u]
    if not bool(torch.isfinite(ev).all()):
        raise BlockFPError(f"mxfp8 element contains {elem} NaN / infinity for shape {tuple(u.shape)}")
    v = ev.reshape(*lead, K // 32, 32) * e8m0[s].unsqueeze(-1)
    if not bool(torch.isfinite(v).all()):
        raise BlockFPError(f"mxfp8 dequantized weight contains non-finite values for shape {tuple(u.shape)}")
    out = v.reshape(*lead, K)
    return out.to(dtype) if dtype is not None else out


def dequant_mxfp8_batch(
    data_list: list[np.ndarray],
    scale_list: list[np.ndarray],
    elem: str = "E4M3",
    *,
    device="cuda",
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Bit-exact batched GPU/device dequantization of MXFP8 matrices -> ``[B, N, K]``."""
    return dequant_mxfp8(
        np.stack(data_list, axis=0),
        np.stack(scale_list, axis=0),
        elem=elem,
        device=device,
        dtype=dtype,
    )


def dequant_fp8_e8m0_2d(
    data,
    scale,
    elem: str = "E4M3",
    block_size: tuple[int, int] | None = None,
    *,
    device="cuda",
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Bit-exact device dequantization of 2D block-scaled FP8 + E8M0 ``[*lead, N, K]``."""
    elem = _validate_fp8_elem("fp8_e8m0_2d", elem)
    dev = _resolve_device(device)
    luts = get_luts(dev)
    u = _as_u8_tensor(data, dev).long()
    s = _as_u8_tensor(scale, dev).long()
    if u.ndim < 2:
        raise BlockFPError(f"fp8_e8m0_2d expects >=2D weight, got shape {tuple(u.shape)}")
    if bool((s == 255).any()):
        raise BlockFPError("fp8_e8m0_2d scale byte is 0xFF (E8M0 NaN)")
    N, K = int(u.shape[-2]), int(u.shape[-1])
    ev = luts[elem][u]
    if not bool(torch.isfinite(ev).all()):
        raise BlockFPError(f"fp8_e8m0_2d element contains NaN/Inf for shape {tuple(u.shape)}")
    if s.ndim < 2:
        raise BlockFPError(f"fp8_e8m0_2d expects >=2D scale, got {tuple(s.shape)} for weight {tuple(u.shape)}")
    if s.ndim == u.ndim and tuple(s.shape[:-2]) != tuple(u.shape[:-2]):
        raise BlockFPError(f"fp8_e8m0_2d scale batch {tuple(s.shape[:-2])} != weight batch {tuple(u.shape[:-2])}")
    if s.ndim not in (2, u.ndim):
        raise BlockFPError(f"fp8_e8m0_2d scale shape {tuple(s.shape)} incompatible with weight {tuple(u.shape)}")
    sr, sc = int(s.shape[-2]), int(s.shape[-1])
    if block_size is not None:
        br, bc = int(block_size[0]), int(block_size[1])
        if br <= 0 or bc <= 0 or sr != (N + br - 1) // br or sc != (K + bc - 1) // bc:
            raise BlockFPError(
                f"fp8_e8m0_2d scale shape {tuple(s.shape)} does not match weight {tuple(u.shape)} "
                f"with block_size={(br, bc)}"
            )
    else:
        if sr <= 0 or sc <= 0 or N % sr != 0 or K % sc != 0:
            raise BlockFPError(
                f"fp8_e8m0_2d scale shape {tuple(s.shape)} does not evenly divide weight {tuple(u.shape)}"
            )
        br, bc = N // sr, K // sc
    sf = luts["e8m0"][s]
    if sf.ndim == 2 and u.ndim > 2:
        sf = sf.reshape(*([1] * (u.ndim - 2)), sr, sc)
    out = _mul_2d_block_torch(ev, sf, N, K, br, bc)
    if not bool(torch.isfinite(out).all()):
        raise BlockFPError(f"fp8_e8m0_2d dequantized weight overflows fp32 for shape {tuple(u.shape)}")
    return out.to(dtype) if dtype is not None else out


def dequant_fp8_f32(
    data,
    scale,
    elem: str = "E4M3",
    scale_dtype: str = "F32",
    block_size: tuple[int, int] | None = None,
    *,
    device="cuda",
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Bit-exact device dequantization of HF FP8 (E4M3/E5M2) with F32/F16/BF16 scalar, per-row, or 2D block scale."""
    elem = _validate_fp8_elem("fp8_f32", elem)
    dev = _resolve_device(device)
    luts = get_luts(dev)
    u = _as_u8_tensor(data, dev).long()
    if u.ndim < 2:
        raise BlockFPError(f"fp8_f32 expects >=2D weight, got shape {tuple(u.shape)}")
    N, K = int(u.shape[-2]), int(u.shape[-1])
    ev = luts[elem][u]
    sf = _as_scale_f32_tensor(scale, scale_dtype, dev)

    # Determine per-matrix scale shape (stripping matching leading batch dims if present)
    lead = tuple(u.shape[:-2])
    if sf.ndim == 0 or sf.numel() == 1:
        out = ev * sf.reshape(1)
    elif lead and sf.ndim >= len(lead) and tuple(sf.shape[: len(lead)]) == lead:
        s_mat = tuple(sf.shape[len(lead) :])
        if len(s_mat) == 0:
            out = ev * sf.reshape(*lead, 1, 1)
        elif s_mat == (1,) or s_mat == (1, 1):
            out = ev * sf.reshape(*lead, 1, 1)
        elif s_mat == (N,):
            out = ev * sf.unsqueeze(-1)
        elif s_mat == (N, 1):
            out = ev * sf
        elif len(s_mat) == 2:
            sr, sc = s_mat
            if sr <= 0 or sc <= 0 or sr > N or sc > K:
                raise BlockFPError(f"fp8_f32 scale shape {tuple(sf.shape)} incompatible with weight shape {tuple(u.shape)}")
            if block_size is not None:
                br, bc = int(block_size[0]), int(block_size[1])
                if br <= 0 or bc <= 0 or sr != (N + br - 1) // br or sc != (K + bc - 1) // bc:
                    raise BlockFPError(
                        f"fp8_f32 scale shape {tuple(sf.shape)} does not match weight shape {tuple(u.shape)} "
                        f"with weight_block_size={(br, bc)}"
                    )
            else:
                if N % sr != 0 or K % sc != 0:
                    raise BlockFPError(
                        f"fp8_f32 scale shape {tuple(sf.shape)} does not evenly divide weight shape {tuple(u.shape)} "
                        f"and no weight_block_size was provided"
                    )
                br, bc = N // sr, K // sc
            out = _mul_2d_block_torch(ev, sf, N, K, br, bc)
        else:
            raise BlockFPError(f"fp8_f32 unsupported scale shape {tuple(sf.shape)} for weight shape {tuple(u.shape)}")
    elif sf.ndim == 1 and int(sf.shape[0]) == N:
        out = ev * sf.reshape(*([1] * len(lead)), N, 1)
    elif sf.ndim == 2:
        sr, sc = int(sf.shape[0]), int(sf.shape[1])
        if sr <= 0 or sc <= 0 or sr > N or sc > K:
            raise BlockFPError(f"fp8_f32 scale shape {tuple(sf.shape)} incompatible with weight shape {tuple(u.shape)}")
        if sr == N and sc == 1:
            out = ev * sf.reshape(*([1] * len(lead)), N, 1)
        else:
            if block_size is not None:
                br, bc = int(block_size[0]), int(block_size[1])
                if br <= 0 or bc <= 0 or sr != (N + br - 1) // br or sc != (K + bc - 1) // bc:
                    raise BlockFPError(
                        f"fp8_f32 scale shape {tuple(sf.shape)} does not match weight shape {tuple(u.shape)} "
                        f"with weight_block_size={(br, bc)}"
                    )
            else:
                if N % sr != 0 or K % sc != 0:
                    raise BlockFPError(
                        f"fp8_f32 scale shape {tuple(sf.shape)} does not evenly divide weight shape {tuple(u.shape)} "
                        f"and no weight_block_size was provided"
                    )
                br, bc = N // sr, K // sc
            sf_b = sf.reshape(*([1] * len(lead)), sr, sc) if lead else sf
            out = _mul_2d_block_torch(ev, sf_b, N, K, br, bc)
    else:
        raise BlockFPError(f"fp8_f32 unsupported scale shape {tuple(sf.shape)} for weight shape {tuple(u.shape)}")

    if not bool(torch.isfinite(out).all()):
        raise BlockFPError(f"fp8_f32 dequantized weight contains non-finite values (NaN or Inf) for shape {tuple(u.shape)}")
    return out.to(dtype) if dtype is not None else out


def dequant_blockfp(
    kind: str,
    data,
    scale,
    *,
    tensor_scale=None,
    elem: str | None = None,
    scale_dtype: str = "F32",
    block_size: tuple[int, int] | None = None,
    device="cuda",
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Dispatch device dequantization across all supported block-FP formats."""
    k = _canonical_kind(kind)
    if k == "mxfp4":
        return dequant_mxfp4(data, scale, device=device, dtype=dtype)
    if k == "nvfp4":
        return dequant_nvfp4(data, scale, tensor_scale, device=device, dtype=dtype)
    if k == "mxfp8":
        return dequant_mxfp8(data, scale, elem=elem or "E4M3", device=device, dtype=dtype)
    if k == "fp8_e8m0_2d":
        return dequant_fp8_e8m0_2d(data, scale, elem=elem or "E4M3", block_size=block_size, device=device, dtype=dtype)
    if k == "fp8_f32":
        return dequant_fp8_f32(
            data, scale, elem=elem or "E4M3", scale_dtype=scale_dtype, block_size=block_size, device=device, dtype=dtype
        )
    raise BlockFPError(f"dequant_blockfp: unsupported kind {kind!r} (expected one of {sorted(SUPPORTED_GPU_KINDS)})")


# ---------------------------------------------------------------------------------------------------- Compact Staging
def _array_nbytes(obj) -> int:
    if obj is None:
        return 0
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, (list, tuple)):
        return sum(_array_nbytes(x) for x in obj)
    return 0


def _effective_expert_chunk(requested: int, n_rows: int, n_cols: int) -> int:
    mat_elems = max(1, int(n_rows) * int(n_cols))
    cap = max(1, MAX_CHUNK_ELEMS // mat_elems)
    return max(1, min(int(requested), cap))


@dataclass(frozen=True)
class PackedBlockFP:
    """Immutable host-staged packed block-FP weight for chunked GPU-LUT dequantization in ``build_layer()``.

    Holds compact shipped bytes (~4.25-8.25 bpw) instead of 32 bpw FP32 and supports:
      - 2D weights ``[N, K]`` and fused 3D expert stacks ``[E, N, K]``
      - Per-expert lists stacked lazily without copying host arrays (``stack_experts``)
      - Row-concatenated per-expert pairs such as ``[gate; up]`` (``concat_rows``)
      - Deferred dim=-2 row permutation (e.g. Inkling-2 interleaved ``gate_up``) and transpose
      - CPU-offload compatibility (dequantizing chunk-by-chunk into ``dtype`` without host FP32 blowup)
    """

    kind: str
    shape: tuple[int, ...]
    data: np.ndarray | list[np.ndarray] | None
    scale: np.ndarray | list[np.ndarray] | None
    tensor_scale: float | np.ndarray | None = None
    elem: str | None = None
    scale_dtype: str = "F32"
    block_size: tuple[int, int] | None = None
    row_order: np.ndarray | None = None
    transpose: bool = False
    cat_parts: tuple["PackedBlockFP", ...] | None = None

    @property
    def nbytes(self) -> int:
        if self.cat_parts is not None:
            return sum(p.nbytes for p in self.cat_parts)
        return _array_nbytes(self.data) + _array_nbytes(self.scale) + _array_nbytes(self.tensor_scale)

    @classmethod
    def from_block_source(
        cls,
        src: blockfp.BlockSource,
        *,
        row_order: np.ndarray | None = None,
        transpose: bool = False,
    ) -> "PackedBlockFP":
        """Read a ``BlockSource``'s shipped bytes into a compact host-staged ``PackedBlockFP``."""
        if not is_packed_blockfp_source(src):
            raise BlockFPError(f"{src.name}: source format {src.kind!r} is not supported by PackedBlockFP")
        k = _canonical_kind(src.kind)
        sk = src.scale_name or (src.name + ("_scale_inv" if k in ("fp8_f32", "fp8_e8m0_2d") else "_scale"))
        md = src._mm(src.name)
        ms = src._mm(sk)
        if _FILEBACKED_BLOCK_SOURCE:
            if (
                isinstance(md, np.memmap)
                and isinstance(ms, np.memmap)
                and bool(md.flags["C_CONTIGUOUS"])
                and bool(ms.flags["C_CONTIGUOUS"])
            ):
                d, s = md, ms
                if _FILEBACKED_ON_RESULT is not None:
                    _FILEBACKED_ON_RESULT(True)
            else:
                d = np.array(md, order="C")
                s = np.array(ms, order="C")
                if _FILEBACKED_ON_RESULT is not None:
                    _FILEBACKED_ON_RESULT(False)
        else:
            d = np.array(md, order="C")
            s = np.array(ms, order="C")
        sd = str(src.raw[sk]["dtype"])
        if k == "nvfp4":
            ts = float(src.scales[0]) if src.experts is None else np.asarray(src.scales, dtype=np.float32)
        else:
            ts = None
        base_shape = tuple(int(x) for x in src.shape)
        out_shape = base_shape[:-2] + (base_shape[-1], base_shape[-2]) if transpose else base_shape
        ro = None if row_order is None else np.ascontiguousarray(row_order, dtype=np.int64)
        return cls(
            kind=k,
            shape=out_shape,
            data=d,
            scale=s,
            tensor_scale=ts,
            elem=src.elem,
            scale_dtype=sd,
            block_size=src.block_size,
            row_order=ro,
            transpose=bool(transpose),
        )

    @classmethod
    def stack_experts(cls, items: list["PackedBlockFP"]) -> "PackedBlockFP":
        """Stack ``E`` 2D ``PackedBlockFP`` expert matrices into one 3D ``[E, N, K]`` view without copying bytes."""
        if not items:
            raise ValueError("stack_experts requires at least one PackedBlockFP")
        first = items[0]
        if len(first.shape) != 2 or first.cat_parts is not None:
            raise ValueError(f"stack_experts expects plain 2D PackedBlockFP items, got shape {first.shape}")
        for it in items[1:]:
            if (
                it.kind != first.kind
                or it.shape != first.shape
                or it.elem != first.elem
                or it.scale_dtype != first.scale_dtype
                or it.block_size != first.block_size
                or it.transpose != first.transpose
                or it.cat_parts is not None
                or (it.row_order is None) != (first.row_order is None)
                or (it.row_order is not None and not np.array_equal(it.row_order, first.row_order))
            ):
                raise BlockFPError("stack_experts: incompatible PackedBlockFP expert metadata")
        ts = (
            np.asarray([float(it.tensor_scale) for it in items], dtype=np.float32)
            if first.kind == "nvfp4"
            else None
        )
        return cls(
            kind=first.kind,
            shape=(len(items), first.shape[0], first.shape[1]),
            data=[it.data for it in items],
            scale=[it.scale for it in items],
            tensor_scale=ts,
            elem=first.elem,
            scale_dtype=first.scale_dtype,
            block_size=first.block_size,
            row_order=first.row_order,
            transpose=first.transpose,
        )

    @classmethod
    def concat_rows(cls, *parts: "PackedBlockFP") -> "PackedBlockFP":
        """Lazily concatenate compatible ``PackedBlockFP`` tensors along ``dim=-2`` (e.g. ``[gate; up]``)."""
        if len(parts) < 2:
            raise ValueError("concat_rows requires at least two PackedBlockFP parts")
        lead = parts[0].shape[:-2]
        cols = parts[0].shape[-1]
        total_rows = 0
        for p in parts:
            if p.shape[:-2] != lead or p.shape[-1] != cols:
                raise ValueError(f"concat_rows: incompatible shapes {[x.shape for x in parts]}")
            total_rows += p.shape[-2]
        return cls(
            kind=parts[0].kind,
            shape=(*lead, total_rows, cols),
            data=None,
            scale=None,
            cat_parts=tuple(parts),
        )

    def with_row_order(self, row_order: np.ndarray | None) -> "PackedBlockFP":
        """Return a new ``PackedBlockFP`` with dim=-2 rows permuted by ``row_order`` on dequant."""
        if row_order is None:
            return self
        ro = np.ascontiguousarray(row_order, dtype=np.int64)
        if ro.ndim != 1 or int(ro.shape[0]) != int(self.shape[-2]):
            raise BlockFPError(f"row_order length {ro.shape} != dim=-2 size {self.shape[-2]}")
        if self.row_order is not None and not self.transpose:
            ro = np.ascontiguousarray(self.row_order[ro], dtype=np.int64)
        return PackedBlockFP(
            kind=self.kind,
            shape=self.shape,
            data=self.data,
            scale=self.scale,
            tensor_scale=self.tensor_scale,
            elem=self.elem,
            scale_dtype=self.scale_dtype,
            block_size=self.block_size,
            row_order=ro,
            transpose=self.transpose,
            cat_parts=self.cat_parts,
        )

    def with_transpose(self) -> "PackedBlockFP":
        """Return a new ``PackedBlockFP`` transposed across the last two dimensions on dequant."""
        new_shape = self.shape[:-2] + (self.shape[-1], self.shape[-2])
        return PackedBlockFP(
            kind=self.kind,
            shape=new_shape,
            data=self.data,
            scale=self.scale,
            tensor_scale=self.tensor_scale,
            elem=self.elem,
            scale_dtype=self.scale_dtype,
            block_size=self.block_size,
            row_order=self.row_order,
            transpose=not self.transpose,
            cat_parts=self.cat_parts,
        )

    def _slice_3d_chunk(self, e0: int, e1: int, E: int):
        if isinstance(self.data, list):
            d_c = np.stack(self.data[e0:e1], axis=0)
            s_c = np.stack(self.scale[e0:e1], axis=0)
        else:
            d_c = self.data[e0:e1]
            s = self.scale
            if self.kind in ("fp8_f32", "fp8_e8m0_2d"):
                per_exp = s.ndim == 3 or (s.ndim >= 1 and int(s.shape[0]) == E and s.size > 1)
                s_c = s[e0:e1] if per_exp else s
            else:
                s_c = s[e0:e1]
        if self.kind == "nvfp4" and isinstance(self.tensor_scale, np.ndarray) and self.tensor_scale.ndim >= 1:
            ts_c = self.tensor_scale[e0:e1]
        else:
            ts_c = self.tensor_scale
        return d_c, s_c, ts_c

    def _dequant_3d_slice(
        self,
        e0: int,
        e1: int,
        E: int,
        comp_dev: torch.device,
        dtype: torch.dtype,
        row_order_t: torch.Tensor | None,
    ) -> torch.Tensor:
        d_c, s_c, ts_c = self._slice_3d_chunk(e0, e1, E)
        val = dequant_blockfp(
            self.kind,
            d_c,
            s_c,
            tensor_scale=ts_c,
            elem=self.elem,
            scale_dtype=self.scale_dtype,
            block_size=self.block_size,
            device=comp_dev,
            dtype=dtype,
        )
        if row_order_t is not None:
            val = val.index_select(-2, row_order_t)
        if self.transpose:
            val = val.transpose(-2, -1).contiguous()
        return val

    def _dequant_2d(
        self,
        dst_dev: torch.device,
        comp_dev: torch.device,
        dtype: torch.dtype,
        row_chunk: int,
    ) -> torch.Tensor:
        N_raw = int(self.shape[-1] if self.transpose else self.shape[-2])
        K_raw = int(self.shape[-2] if self.transpose else self.shape[-1])
        can_strip = (self.row_order is None) and (not self.transpose) and (N_raw > row_chunk)
        strip_mode = None
        eff_rc = int(row_chunk)
        if can_strip:
            if self.kind in ("mxfp4", "nvfp4", "mxfp8"):
                strip_mode = "per_row"
            else:
                s = self.scale
                if s.ndim == 0 or s.size == 1:
                    strip_mode = "scalar"
                elif (s.ndim == 1 and int(s.shape[0]) == N_raw) or (
                    s.ndim == 2 and int(s.shape[0]) == N_raw and int(s.shape[1]) == 1
                ):
                    strip_mode = "per_row"
                elif s.ndim == 2:
                    sr, sc = int(s.shape[0]), int(s.shape[1])
                    if self.block_size is not None:
                        br, bc = int(self.block_size[0]), int(self.block_size[1])
                    elif sr > 0 and sc > 0 and N_raw % sr == 0 and K_raw % sc == 0:
                        br, bc = N_raw // sr, K_raw // sc
                    else:
                        br, bc = None, None
                    if br is not None and br > 0 and bc is not None and bc > 0 and sr == (N_raw + br - 1) // br:
                        eff_rc = max(br, (int(row_chunk) // br) * br)
                        strip_mode = ("block2d", br, bc)

        if strip_mode is not None:
            out = torch.empty(self.shape, device=dst_dev, dtype=dtype)
            for r0 in range(0, N_raw, eff_rc):
                r1 = min(N_raw, r0 + eff_rc)
                d_s = self.data[r0:r1]
                if strip_mode == "scalar":
                    s_s, bs = self.scale, self.block_size
                elif strip_mode == "per_row":
                    s_s, bs = self.scale[r0:r1], self.block_size
                else:
                    _, br, bc = strip_mode
                    s_s = self.scale[r0 // br : (r1 + br - 1) // br]
                    bs = (br, bc)
                val = dequant_blockfp(
                    self.kind,
                    d_s,
                    s_s,
                    tensor_scale=self.tensor_scale,
                    elem=self.elem,
                    scale_dtype=self.scale_dtype,
                    block_size=bs,
                    device=comp_dev,
                    dtype=dtype,
                )
                out[r0:r1] = val if dst_dev == comp_dev else val.to(dst_dev)
            return out

        val = dequant_blockfp(
            self.kind,
            self.data,
            self.scale,
            tensor_scale=self.tensor_scale,
            elem=self.elem,
            scale_dtype=self.scale_dtype,
            block_size=self.block_size,
            device=comp_dev,
            dtype=dtype,
        )
        if self.row_order is not None:
            ro_t = torch.from_numpy(self.row_order).to(device=comp_dev, dtype=torch.long)
            val = val.index_select(-2, ro_t)
        if self.transpose:
            val = val.transpose(-2, -1).contiguous()
        return val if dst_dev == comp_dev else val.to(dst_dev)

    def dequant_into(
        self,
        out: torch.Tensor,
        *,
        compute_device=None,
        chunk: int = DEFAULT_EXPERT_CHUNK,
        row_chunk: int = DEFAULT_ROW_CHUNK,
    ) -> torch.Tensor:
        """Stream-dequantize directly into preallocated ``out`` (zero intermediate full-tensor host buffer)."""
        if tuple(out.shape) != tuple(self.shape):
            raise BlockFPError(f"PackedBlockFP.dequant_into: out shape {tuple(out.shape)} != {self.shape}")
        dst_dev = _resolve_device(out.device)
        comp_dev = _resolve_device(compute_device) if compute_device is not None else dst_dev
        dtype = out.dtype

        if self.cat_parts is not None and len(self.shape) == 3 and not self.transpose and self.row_order is None:
            E = int(self.shape[0])
            eff_chunk = _effective_expert_chunk(chunk, self.shape[1], self.shape[2])
            part_ros = [
                None if p.row_order is None else torch.from_numpy(p.row_order).to(device=comp_dev, dtype=torch.long)
                for p in self.cat_parts
            ]
            for e0 in range(0, E, eff_chunk):
                e1 = min(E, e0 + eff_chunk)
                row_off = 0
                for p, ro_t in zip(self.cat_parts, part_ros):
                    n_p = int(p.shape[-2])
                    val = p._dequant_3d_slice(e0, e1, E, comp_dev, dtype, ro_t)
                    out[e0:e1, row_off : row_off + n_p] = val if dst_dev == comp_dev else val.to(dst_dev)
                    row_off += n_p
            return out

        if self.cat_parts is None and len(self.shape) == 3:
            E = int(self.shape[0])
            eff_chunk = _effective_expert_chunk(chunk, self.shape[1], self.shape[2])
            ro_t = (
                None
                if self.row_order is None
                else torch.from_numpy(self.row_order).to(device=comp_dev, dtype=torch.long)
            )
            for e0 in range(0, E, eff_chunk):
                e1 = min(E, e0 + eff_chunk)
                val = self._dequant_3d_slice(e0, e1, E, comp_dev, dtype, ro_t)
                out[e0:e1] = val if dst_dev == comp_dev else val.to(dst_dev)
            return out

        out.copy_(self.dequant_to(dst_dev, dtype, compute_device=comp_dev, chunk=chunk, row_chunk=row_chunk))
        return out

    def dequant_to(
        self,
        device,
        dtype: torch.dtype,
        *,
        compute_device=None,
        chunk: int = DEFAULT_EXPERT_CHUNK,
        row_chunk: int = DEFAULT_ROW_CHUNK,
    ) -> torch.Tensor:
        """Dequantize chunk-by-chunk into a newly allocated ``[... ]`` tensor on ``device`` in ``dtype``.

        When ``device`` is CPU (e.g. ``--offload-experts``), allocates only the compact destination ``dtype``
        on CPU and dequantizes one small chunk at a time on ``compute_device`` (GPU if supplied, else CPU)
        so host RAM never explodes to full FP32.
        """
        dst_dev = _resolve_device(device)
        comp_dev = _resolve_device(compute_device) if compute_device is not None else dst_dev

        if self.cat_parts is not None:
            if len(self.shape) == 3 and not self.transpose and self.row_order is None:
                out = torch.empty(self.shape, device=dst_dev, dtype=dtype)
                return self.dequant_into(out, compute_device=comp_dev, chunk=chunk, row_chunk=row_chunk)
            # General fallback (2D concat, or row_order / transpose applied on top of concat_rows)
            raw_parts = [
                p.dequant_to(comp_dev, dtype, compute_device=comp_dev, chunk=chunk, row_chunk=row_chunk)
                for p in self.cat_parts
            ]
            cat = torch.cat(raw_parts, dim=-2)
            del raw_parts
            if self.row_order is not None:
                ro_t = torch.from_numpy(self.row_order).to(device=comp_dev, dtype=torch.long)
                cat = cat.index_select(-2, ro_t)
            if self.transpose:
                cat = cat.transpose(-2, -1).contiguous()
            return cat if dst_dev == comp_dev else cat.to(dst_dev)

        if len(self.shape) == 2:
            return self._dequant_2d(dst_dev, comp_dev, dtype, row_chunk)

        if len(self.shape) == 3:
            out = torch.empty(self.shape, device=dst_dev, dtype=dtype)
            return self.dequant_into(out, compute_device=comp_dev, chunk=chunk, row_chunk=row_chunk)

        raise BlockFPError(f"PackedBlockFP: unsupported tensor rank {len(self.shape)} for shape {self.shape}")


def materialize_tensor(
    val: torch.Tensor | PackedBlockFP,
    device,
    dtype: torch.dtype,
    *,
    compute_device=None,
    chunk: int = DEFAULT_EXPERT_CHUNK,
    row_chunk: int = DEFAULT_ROW_CHUNK,
) -> torch.Tensor:
    """Materialize either a ``PackedBlockFP`` (chunked GPU-LUT dequant) or plain ``torch.Tensor`` onto ``device``/``dtype``."""
    if isinstance(val, PackedBlockFP):
        return val.dequant_to(
            device=device,
            dtype=dtype,
            compute_device=compute_device,
            chunk=chunk,
            row_chunk=row_chunk,
        )
    dst_dev = _resolve_device(device)
    if val.device.type == "cpu" and dst_dev.type == "cuda" and dtype.itemsize < val.dtype.itemsize:
        return val.to(dtype).to(dst_dev)
    return val.to(device=dst_dev, dtype=dtype)
