# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Block-scaled float source checkpoint readers (NVFP4, MXFP8, MXFP4, FP8).

Element and scale formats (exact decodes to fp32; numpy lookup tables, no float8 support of the platform needed):
  E2M1   (NVFP4 element, 4 bits s.ee.m)  0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives (nibble 8 = -0.0)
  E4M3   (OCP float8 e4m3fn: NVFP4 block scale, MXFP8 element) bias 7, subnormals m 2^-9, no infinities,
         S.1111.111 (0x7F / 0xFF) is NaN
  E5M2   (OCP float8 e5m2: MXFP8 element) bias 15, subnormals m 2^-16, exponent 31 = infinity (m 0) / NaN
  E8M0   (MXFP8 block scale) 2^(u - 127), u = 255 is NaN
Values (= the official loader's fp32 numbers, transformers core_model_loading.Inkling2LoopDequantizeExperts):
  nvfp4  w[r, c] = fl32(fl32(E2M1(nibble) * E4M3(scale[r, c // 16])) * tensor_scale); the inner product is exact
         (at most 5 significant bits), so this is one rounding
  mxfp8  w[r, c] = fp8(byte[r, c]) * 2^(scale[r, c // 32] - 127) (exact in fp32 for every finite result)
Byte layout (row-major as shipped): nvfp4 `fp4` [N, K/2], byte j of row r = column 2j (LOW nibble) | column 2j+1 (HIGH
nibble) << 4, `scale` [N, K/16] E4M3 bytes; mxfp8 `fp8` [N, K] element bytes, `scale` [N, K/32] E8M0 bytes.

Sources: a checkpoint whose hf_quant_config.json lists parameter groups with weight_transform `nvfp4_nearest` /
`mxfp8_nearest` (Thinking Machines' Inkling-2 releases, quant_method inkling2): weight W (NVFP4: U8 [.., N, K/2];
MXFP8: F8_E4M3 / F8_E5M2 [.., N, K]) with companions W_scale (NVFP4: F8_E4M3 [.., N, K/16]; MXFP8: U8 [.., N, K/32]),
and for NVFP4 (weight_scale_format `amax_denominator`) W_amax F32 [E] (one per expert; [1] for a 2-D weight) and
W_outer_scale_denominator F32 [1]: tensor_scale of expert e = fl32(amax[e] / denominator). The stored scale shape
decides the block (1 x 16 / 1 x 32 per row; the MXFP8 config's weight_block_shape [32, 32] disagrees with the stored
scales, which differ row to row: measured on Inkling-2-Mini layer 20, 64 of 64 rows distinct).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class BlockFPError(ValueError):
    """A block-scaled source or record that cannot be decoded exactly (names the tensor and the fault)."""


def _e4m3_table() -> np.ndarray:
    b = np.arange(256, dtype=np.int32)
    e, m = (b >> 3) & 15, (b & 7).astype(np.float64)
    v = np.where(e == 0, m * 2.0 ** -9, (1 + m / 8) * np.exp2(e - 7.0))
    v = np.where(b & 0x80, -v, v)
    v[(b & 0x7F) == 0x7F] = np.nan
    return v.astype(np.float32)


def _e5m2_table() -> np.ndarray:
    b = np.arange(256, dtype=np.int32)
    e, m = (b >> 2) & 31, (b & 3).astype(np.float64)
    with np.errstate(over="ignore"):
        v = np.where(e == 0, m * 2.0 ** -16, (1 + m / 4) * np.exp2(e - 15.0))
    v = np.where(e == 31, np.where(m == 0, np.inf, np.nan), v)
    v = np.where(b & 0x80, -v, v)
    return v.astype(np.float32)


E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
E4M3 = _e4m3_table()
E5M2 = _e5m2_table()
ELEM = {"E4M3": E4M3, "E5M2": E5M2}           # MXFP8 element formats (record key `elem`)
ELEM_DTYPE = {"F8_E4M3": "E4M3", "F8_E5M2": "E5M2"}   # safetensors dtype -> elem
E8M0_DTYPES = ("U8", "F8_E8M0")               # safetensors dtypes carrying OCP E8M0 scale bytes (Inkling/Ergo U8; DeepSeek F8_E8M0)
FP4_PACKED_DTYPES = ("U8", "I8")              # safetensors dtypes carrying packed 2xE2M1 FP4 bytes (Ergo/Inkling U8; DeepSeek I8)
E8M0 = np.append(np.ldexp(np.float32(1), np.arange(255) - 127), np.nan).astype(np.float32)   # 255 = NaN
BLOCK = {"nvfp4": 16, "mxfp8": 32, "mxfp4": 32}            # values per scale (one row)
KINDS = ("nvfp4", "mxfp8")
FLT_MAX = float(np.finfo(np.float32).max)

# Pluggable source-checkpoint quantization format registry.
# Contributors can call register_source_format(...) to add new source formats without modifying ckpt.py.
SOURCE_FORMATS: dict[str, dict] = {}


def register_source_format(name: str, *, decoder, passthrough: bool = False, elem_bits: float | None = None) -> None:
    """Register a source checkpoint weight format decoder (returns fp32 values matching the official loader)."""
    SOURCE_FORMATS[str(name)] = {
        "name": str(name),
        "decoder": decoder,
        "passthrough": bool(passthrough),
        "elem_bits": elem_bits,
    }


def bits_per_weight(kind: str) -> float:
    """stored bits per weight of a source/pass-through kind: element bits + scale overhead."""
    if kind in SOURCE_FORMATS and SOURCE_FORMATS[kind]["elem_bits"] is not None:
        return float(SOURCE_FORMATS[kind]["elem_bits"])
    return {"nvfp4": 4 + 8 / 16, "mxfp8": 8 + 8 / 32, "mxfp4": 4 + 8 / 32, "fp8_f32": 8.0, "fp8_e8m0_2d": 8.0}[kind]


def is_fp32(x) -> bool:
    return isinstance(x, float) and np.isfinite(x) and float(np.float32(x)) == x


def tensor_scale(amax: float, den: float, what: str) -> float:
    """fl32(amax / den) as the official loader computes it (fp32 / fp32), checked: amax finite >= 0, den finite > 0"""
    a, d = np.float32(amax), np.float32(den)
    if not (np.isfinite(a) and a >= 0):
        raise BlockFPError(f"{what}: amax {float(a)!r} must be finite and >= 0")
    if not (np.isfinite(d) and d > 0):
        raise BlockFPError(f"{what}: outer_scale_denominator {float(d)!r} must be finite and > 0")
    return float(a / d)


def check_shape(kind: str, N: int, K: int, what: str) -> None:
    if N <= 0 or K <= 0 or N % 16 or K % BLOCK[kind] or (kind == "nvfp4" and K % 16):
        raise BlockFPError(f"{what}: {kind} shape [{N}, {K}]: N a positive multiple of 16, K of {BLOCK[kind]}")


def check_bytes(kind: str, data: np.ndarray, scale: np.ndarray, ts, elem, what: str) -> None:
    """the refusals of SPEC §5.10 / §5.11 on a record's bytes: NaN scale bytes, NaN / infinite MXFP8 element bytes, a
    tensor_scale that is not a finite fp32 >= 0, a decoded value that is not finite (overflow; checked by the bound
    6 * max|E4M3 scale| * tensor_scale resp. max|element| * 2^(max scale - 127), exactly when the bound overflows)"""
    if kind == "nvfp4":
        if not (is_fp32(ts) and ts >= 0):
            raise BlockFPError(f"{what}: tensor_scale {ts!r} must be a finite fp32 value >= 0")
        bad = (scale & 0x7F) == 0x7F
        if bad.any():
            i = int(np.flatnonzero(bad.reshape(-1))[0])
            raise BlockFPError(f"{what}: scale byte {i} is 0x{int(scale.reshape(-1)[i]):02X}, an E4M3 NaN")
        with np.errstate(over="ignore"):
            top = np.float32(6) * np.abs(E4M3[scale]).max() * np.float32(ts)
        if not np.isfinite(top) and not np.isfinite(nvfp4_values(data, scale, ts)).all():
            raise BlockFPError(f"{what}: a decoded value overflows fp32 (tensor_scale {ts!r})")
        return
    if elem not in ELEM:
        raise BlockFPError(f"{what}: elem {elem!r}; one of {sorted(ELEM)}")
    if (scale == 255).any():
        i = int(np.flatnonzero(scale.reshape(-1) == 255)[0])
        raise BlockFPError(f"{what}: scale byte {i} is 0xFF, the E8M0 NaN")
    bad = ~np.isfinite(ELEM[elem][data])
    if bad.any():
        i = int(np.flatnonzero(bad.reshape(-1))[0])
        raise BlockFPError(f"{what}: element byte {i} is 0x{int(data.reshape(-1)[i]):02X}, an {elem} NaN / infinity")
    with np.errstate(over="ignore"):
        top = np.abs(ELEM[elem][data]).max() * E8M0[scale.max()]
    if not np.isfinite(top) and not np.isfinite(mxfp8_values(data, scale, elem)).all():
        raise BlockFPError(f"{what}: a decoded value overflows fp32")


def nvfp4_values(fp4: np.ndarray, scale: np.ndarray, ts: float) -> np.ndarray:
    """fp32 [N, K] of NVFP4 bytes fp4 uint8 [N, K/2] (low nibble first), scale uint8 [N, K/16] (E4M3), tensor_scale"""
    N, H = fp4.shape
    v = np.empty((N, 2 * H), dtype=np.float32)
    v[:, 0::2] = E2M1[fp4 & 15]
    v[:, 1::2] = E2M1[fp4 >> 4]
    v = v.reshape(N, -1, 16)
    with np.errstate(over="ignore", invalid="ignore"):
        v *= E4M3[scale][:, :, None]
        v *= np.float32(ts)
    return v.reshape(N, 2 * H)


def mxfp8_values(fp8: np.ndarray, scale: np.ndarray, elem: str) -> np.ndarray:
    """fp32 [N, K] of MXFP8 element bytes fp8 uint8 [N, K] (elem E4M3 / E5M2), scale uint8 [N, K/32] (E8M0)"""
    N, K = fp8.shape
    v = ELEM[elem][fp8].reshape(N, -1, 32)
    with np.errstate(over="ignore", invalid="ignore"):
        v *= E8M0[scale][:, :, None]
    return v.reshape(N, K)


def _mul_2d_block_scale(v: np.ndarray, s: np.ndarray, br: int, bc: int) -> np.ndarray:
    """Multiply ``v [N, K]`` by 2D block scale ``s [sr, sc]`` without allocating a full ``[N, K]`` expanded scale copy."""
    N, K = v.shape
    sr, sc = s.shape
    if N == sr * br and K == sc * bc:
        out = v.reshape(sr, br, sc, bc) * s[:, None, :, None]
        return out.reshape(N, K)
    if br == 1 and sr == N:
        out = np.empty_like(v, dtype=np.float32)
        for c_i in range(sc):
            c0, c1 = c_i * bc, min(K, (c_i + 1) * bc)
            out[:, c0:c1] = v[:, c0:c1] * s[:, c_i : c_i + 1]
        return out
    # Partial edge block fallback (in-place per row-block strip to keep peak memory small)
    out = np.empty_like(v, dtype=np.float32)
    for r_i in range(sr):
        r0, r1 = r_i * br, min(N, (r_i + 1) * br)
        for c_i in range(sc):
            c0, c1 = c_i * bc, min(K, (c_i + 1) * bc)
            out[r0:r1, c0:c1] = v[r0:r1, c0:c1] * s[r_i, c_i]
    return out


def fp8_f32_values(
    fp8: np.ndarray,
    scale: np.ndarray,
    elem: str,
    scale_dtype: str = "F32",
    block_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """fp32 [N, K] of standard HF FP8 weight (F8_E4M3/F8_E5M2) with F32/F16/BF16 per-tensor, per-row, or 2D block scale."""
    N, K = fp8.shape
    v = ELEM[elem][fp8].astype(np.float32, copy=False)
    if scale_dtype == "BF16":
        u32 = scale.astype(np.uint32) << 16
        s = u32.view(np.float32)
    else:
        s = scale.astype(np.float32, copy=False)
    if s.ndim == 0 or s.size == 1:
        out = v * np.float32(s.reshape(-1)[0])
    elif s.ndim == 1 and s.shape[0] == N:
        out = v * s[:, None]
    elif s.ndim == 2:
        sr, sc = s.shape
        if sr <= 0 or sc <= 0 or sr > N or sc > K:
            raise BlockFPError(f"fp8_f32 scale shape {s.shape} incompatible with weight shape {(N, K)}")
        if sr == N and sc == 1:
            out = v * s
        elif block_size is not None:
            br, bc = int(block_size[0]), int(block_size[1])
            if br <= 0 or bc <= 0 or sr != (N + br - 1) // br or sc != (K + bc - 1) // bc:
                raise BlockFPError(
                    f"fp8_f32 scale shape {s.shape} does not match weight shape {(N, K)} with weight_block_size={(br, bc)}"
                )
            out = _mul_2d_block_scale(v, s, br, bc)
        else:
            if N % sr != 0 or K % sc != 0:
                raise BlockFPError(
                    f"fp8_f32 scale shape {s.shape} does not evenly divide weight shape {(N, K)} and "
                    f"config.json provides no quantization_config.weight_block_size"
                )
            br, bc = N // sr, K // sc
            out = _mul_2d_block_scale(v, s, br, bc)
    else:
        raise BlockFPError(f"fp8_f32 unsupported scale shape {s.shape} for weight shape {(N, K)}")
    out32 = out.astype(np.float32, copy=False)
    if not bool(np.isfinite(out32).all()):
        raise BlockFPError(f"fp8_f32 dequantized weight contains non-finite values (NaN or Inf) for shape {(N, K)}")
    return out32


def mxfp4_values(fp4: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """fp32 [N, K] of OCP MXFP4 bytes fp4 uint8/int8 [N, K/2] (low nibble first, E2M1), scale uint8 [N, K/32] (E8M0)."""
    u = fp4.view(np.uint8)
    sb = scale.view(np.uint8)
    if (sb == 255).any():
        i = int(np.flatnonzero(sb.reshape(-1) == 255)[0])
        raise BlockFPError(f"mxfp4 scale byte {i} is 0xFF (E8M0 NaN)")
    N, H = u.shape
    K = 2 * H
    if sb.shape != (N, K // 32):
        raise BlockFPError(f"mxfp4 scale shape {sb.shape} incompatible with packed weight shape {u.shape} (logical {(N, K)})")
    v = np.empty((N, K), dtype=np.float32)
    v[:, 0::2] = E2M1[u & 15]
    v[:, 1::2] = E2M1[u >> 4]
    with np.errstate(over="ignore", invalid="ignore"):
        out = (v.reshape(N, -1, 32) * E8M0[sb][:, :, None]).reshape(N, K)
    if not bool(np.isfinite(out).all()):
        raise BlockFPError(f"mxfp4 dequantized weight contains non-finite values for shape {(N, K)}")
    return out


def fp8_e8m0_2d_values(
    fp8: np.ndarray,
    scale: np.ndarray,
    elem: str,
    block_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """fp32 [N, K] of 2D block-scaled FP8 weight (F8_E4M3/F8_E5M2) with OCP E8M0 scale [ceil(N/br), ceil(K/bc)]."""
    if elem not in ELEM:
        raise BlockFPError(f"fp8_e8m0_2d unknown elem {elem!r}; expected one of {sorted(ELEM)}")
    sb = scale.view(np.uint8)
    if (sb == 255).any():
        i = int(np.flatnonzero(sb.reshape(-1) == 255)[0])
        raise BlockFPError(f"fp8_e8m0_2d scale byte {i} is 0xFF (E8M0 NaN)")
    u = fp8.view(np.uint8)
    N, K = u.shape
    v = ELEM[elem][u]
    if not bool(np.isfinite(v).all()):
        raise BlockFPError(f"fp8_e8m0_2d element contains NaN/Inf for shape {(N, K)}")
    s = E8M0[sb]
    if s.ndim != 2:
        raise BlockFPError(f"fp8_e8m0_2d expects 2D scale, got {s.shape} for weight {(N, K)}")
    sr, sc = s.shape
    if block_size is not None:
        br, bc = int(block_size[0]), int(block_size[1])
        if br <= 0 or bc <= 0 or sr != (N + br - 1) // br or sc != (K + bc - 1) // bc:
            raise BlockFPError(f"fp8_e8m0_2d scale shape {s.shape} does not match weight {(N, K)} with block_size={(br, bc)}")
    else:
        if sr <= 0 or sc <= 0 or N % sr != 0 or K % sc != 0:
            raise BlockFPError(f"fp8_e8m0_2d scale shape {s.shape} does not evenly divide weight {(N, K)}")
        br, bc = N // sr, K // sc
    with np.errstate(over="ignore", invalid="ignore"):
        out = _mul_2d_block_scale(v, s, br, bc).astype(np.float32, copy=False)
    if not bool(np.isfinite(out).all()):
        raise BlockFPError(f"fp8_e8m0_2d dequantized weight overflows fp32 for shape {(N, K)}")
    return out


def values(kind: str, data: np.ndarray, scale: np.ndarray, ts=None, elem=None, block_size=None) -> np.ndarray:
    if kind == "nvfp4":
        return nvfp4_values(data, scale, ts)
    if kind == "mxfp4":
        return mxfp4_values(data, scale)
    if kind == "fp8_f32":
        return fp8_f32_values(data, scale, elem, block_size=block_size)
    if kind == "fp8_e8m0_2d":
        return fp8_e8m0_2d_values(data, scale, elem, block_size=block_size)
    if kind == "mxfp8":
        return mxfp8_values(data, scale, elem)
    if kind in SOURCE_FORMATS:
        return SOURCE_FORMATS[kind]["decoder"](data, scale, ts=ts, elem=elem, block_size=block_size)
    raise BlockFPError(f"unknown blockfp source format {kind!r}")


register_source_format("nvfp4", decoder=lambda d, s, ts=None, **_: nvfp4_values(d, s, ts), passthrough=False, elem_bits=4.5)
register_source_format("mxfp8", decoder=lambda d, s, elem="E4M3", **_: mxfp8_values(d, s, elem), passthrough=False, elem_bits=8.25)
register_source_format("mxfp4", decoder=lambda d, s, **_: mxfp4_values(d, s), passthrough=False, elem_bits=4.25)
register_source_format("fp8_f32", decoder=lambda d, s, elem="E4M3", block_size=None, **_: fp8_f32_values(d, s, elem, block_size=block_size), passthrough=False, elem_bits=8.0)
register_source_format("fp8_e8m0_2d", decoder=lambda d, s, elem="E4M3", block_size=None, **_: fp8_e8m0_2d_values(d, s, elem, block_size=block_size), passthrough=False, elem_bits=8.0)


_TORCH_LUT_CACHE: dict[tuple[str, str], object] = {}


def _torch_lut(key: str, arr: np.ndarray, dev):
    import torch

    ck = (key, str(dev))
    t = _TORCH_LUT_CACHE.get(ck)
    if t is None:
        t = torch.tensor(arr, dtype=torch.float32, device=dev)
        _TORCH_LUT_CACHE[ck] = t
    return t


def dequant_torch(kind: str, data, scale, ts=None, elem: str | None = None, *, check_finite: bool = False):
    """Vectorized PyTorch (CPU or CUDA) fp32 dequantization of NVFP4, MXFP8, or MXFP4 bytes, bit-exact to
    nvfp4_values / mxfp8_values / mxfp4_values:
      nvfp4: data uint8 [..., N, K/2] (low nibble first), scale uint8/float8_e4m3fn [..., N, K/16], ts float or [E]
      mxfp8: data uint8/float8_e4m3fn/float8_e5m2 [..., N, K], scale uint8 [..., N, K/32], elem 'E4M3' | 'E5M2'
      mxfp4: data uint8/int8 [..., N, K/2] (low nibble first), scale uint8 [..., N, K/32]"""
    import torch
    dev = data.device
    if kind == "nvfp4":
        e2m1 = _torch_lut("E2M1", E2M1, dev)
        u = data.view(torch.uint8).long()
        lo, hi = e2m1[u & 0xF], e2m1[u >> 4]
        v = torch.stack((lo, hi), dim=-1).reshape(*data.shape[:-1], data.shape[-1] * 2)
        sb = scale.view(torch.uint8).long()
        e4 = _torch_lut("E4M3", E4M3, dev)
        v = v.reshape(*sb.shape, 16) * e4[sb][..., None]
        if torch.is_tensor(ts):
            ts_f = ts.to(device=dev, dtype=torch.float32)
            v = v * (ts_f.reshape(-1)[0] if ts_f.numel() == 1 else ts_f.reshape(-1, *([1] * (v.ndim - 1))))
        else:
            v = v * torch.tensor(float(ts), dtype=torch.float32, device=dev)
        out = v.reshape(*data.shape[:-1], data.shape[-1] * 2)
    elif kind == "mxfp8":
        if elem not in ELEM:
            raise BlockFPError(f"mxfp8 elem {elem!r}; expected one of {sorted(ELEM)}")
        tab = _torch_lut(f"ELEM_{elem}", ELEM[elem], dev)
        e8 = _torch_lut("E8M0", E8M0, dev)
        u = data.view(torch.uint8).long()
        sb = scale.view(torch.uint8).long()
        out = (tab[u].reshape(*sb.shape, 32) * e8[sb][..., None]).reshape(data.shape)
    elif kind == "mxfp4":
        e2m1 = _torch_lut("E2M1", E2M1, dev)
        e8 = _torch_lut("E8M0", E8M0, dev)
        u = data.view(torch.uint8).long()
        lo, hi = e2m1[u & 0xF], e2m1[u >> 4]
        v = torch.stack((lo, hi), dim=-1).reshape(*data.shape[:-1], data.shape[-1] * 2)
        sb = scale.view(torch.uint8).long()
        out = (v.reshape(*sb.shape, 32) * e8[sb][..., None]).reshape(*data.shape[:-1], data.shape[-1] * 2)
    else:
        raise BlockFPError(f"dequant_torch: unknown blockfp kind {kind!r} (expected one of {KINDS + ('mxfp4',)})")
    if check_finite and not bool(torch.isfinite(out).all()):
        raise BlockFPError(f"{kind}: dequantized tensor contains non-finite values (NaN or Inf)")
    return out


# ---------------------------------------------------------------------------------------------------- sources
TRANSFORMS = {"nvfp4_nearest": "nvfp4", "mxfp8_nearest": "mxfp8"}
COMPANIONS = ("_scale", "_scale_2", "_amax", "_outer_scale_denominator")


def quant_groups(model_dir) -> dict:
    """{weight name: parameter group} of the block-scaled weights hf_quant_config.json lists (every top-level section
    with parameter_groups; groups of other transforms, e.g. 'cast', are not block-scaled); {} without the file"""
    p = Path(model_dir) / "hf_quant_config.json"
    if not p.is_file():
        return {}
    doc = json.loads(p.read_text())
    out = {}
    for sec in doc.values() if isinstance(doc, dict) else ():
        for g in (sec.get("parameter_groups") or []) if isinstance(sec, dict) else ():
            t = g.get("weight_transform")
            if t not in TRANSFORMS:
                if isinstance(t, str) and ("fp4" in t or "fp8" in t):
                    raise BlockFPError(f"{p}: weight_transform {t!r} is not read (only {sorted(TRANSFORMS)})")
                continue
            for n in g.get("tensors", []):
                if n in out:
                    raise BlockFPError(f"{p}: {n} is listed in two block-scaled parameter groups")
                out[n] = g
    return out


@dataclass
class BlockSource:
    """One block-scaled checkpoint weight: kind nvfp4 / mxfp8, elem (MXFP8), logical shape (E, N, K) or (N, K), the
    raw header entries (`raw` = {tensor name: safetensors header entry with 'base' and 'file'}) and, for NVFP4, the
    per-expert tensor scales. Reads its bytes from the shard files (np.memmap)."""
    name: str
    kind: str
    elem: str | None
    shape: tuple
    raw: dict
    scales: tuple | None = None   # NVFP4: tensor_scale per expert (E entries; one for a 2-D weight)
    scale_name: str | None = None  # companion scale tensor name (default: name + "_scale")
    block_size: tuple[int, int] | None = None  # FP8 2D block size (br, bc) from config.json weight_block_size
    scale_rows: tuple[int, ...] | None = None  # regular grid -> independently blocked TP scale rows

    @property
    def experts(self) -> int | None:
        return self.shape[0] if len(self.shape) == 3 else None

    def _mm(self, which: str) -> np.ndarray:
        data = _memmap(self.raw[which])
        if which == self.scale_name and self.scale_rows is not None:
            return data[list(self.scale_rows)]
        return data

    def _raw_arrays(self, e: int | None, rows) -> tuple[np.ndarray, np.ndarray, float | None]:
        if (e is None) != (self.experts is None):
            raise BlockFPError(f"{self.name}: expert index {e!r} for shape {self.shape}")
        sk = self.scale_name or (self.name + "_scale")
        d, s = self._mm(self.name), self._mm(sk) if self.scale_rows is None else _memmap(self.raw[sk])
        if e is not None:
            d = d[e]
            if s.ndim == len(self.shape):
                s = s[e]
        if rows is not None:
            if not isinstance(rows, slice):
                rows = np.asarray(rows, dtype=np.int64)
                if e is None and isinstance(d, np.memmap) and d.ndim == 2 and rows.ndim == 1:
                    from fitq.convert.mapped_rows import gather_mapped_rows
                    d = gather_mapped_rows(d, rows)
                else:
                    d = d[rows]
                if self.kind not in ("fp8_f32", "fp8_e8m0_2d") or (s.ndim >= 1 and s.shape[0] == self.shape[-2]):
                    if e is None and isinstance(s, np.memmap) and s.ndim == 2 and rows.ndim == 1:
                        from fitq.convert.mapped_rows import gather_mapped_rows
                        s = gather_mapped_rows(s, rows)
                    else:
                        s = s[rows]
            else:
                d = d[rows]
                if self.kind not in ("fp8_f32", "fp8_e8m0_2d") or (s.ndim >= 1 and s.shape[0] == self.shape[-2]):
                    s = s[rows]
        ts = None if self.kind in ("mxfp8", "mxfp4", "fp8_f32", "fp8_e8m0_2d") else self.scales[0 if e is None else e]
        return d, s, ts

    def raw_bytes(self, e: int | None = None, rows=None) -> tuple[np.ndarray, np.ndarray, float | None]:
        """(element bytes [n, K/2 or K], scale bytes [n, K/16 or K/32], tensor_scale or None) of expert e (None for a
        2-D weight), rows = row indices in the order wanted (None = all), as host copies of the shipped bytes"""
        d, s, ts = self._raw_arrays(e, rows)
        return np.array(d, order="C"), np.array(s, order="C"), ts

    def values(self, e: int | None = None, rows=None) -> np.ndarray:
        """fp32 values (the official loader's numbers bit for bit) of expert e / the 2-D weight, rows as raw_bytes"""
        if (e is None) != (self.experts is None):
            raise BlockFPError(f"{self.name}: expert index {e!r} for shape {self.shape}")
        if self.kind in ("fp8_f32", "fp8_e8m0_2d"):
            sk = self.scale_name or (self.name + "_scale_inv")
            sd = self.raw[sk]["dtype"]
            d_all, s_all = self._mm(self.name), self._mm(sk)
            if e is not None:
                d_view = d_all[e]
                s_view = s_all[e] if (
                    s_all.ndim == 3 or (s_all.ndim >= 1 and s_all.shape[0] == self.shape[0] and s_all.size > 1)
                ) else s_all
            else:
                d_view = d_all
                s_view = s_all
            # Fast block/row/scalar slice path for giant 2D FP8 tables (avoids full materialization)
            if isinstance(rows, slice) and rows.step in (None, 1):
                N_tot = int(d_view.shape[0])
                r0, r1, _ = rows.indices(N_tot)
                if r1 == r0:
                    return np.empty((0, int(d_view.shape[1])), dtype=np.float32)
                if r1 > r0:
                    if s_view.size == 1 and self.kind != "fp8_e8m0_2d":
                        d_e = np.array(d_view[r0:r1], order="C")
                        s_e = np.array(s_view, order="C")
                        return fp8_f32_values(d_e, s_e, self.elem, scale_dtype=sd, block_size=self.block_size)
                    if (s_view.ndim == 1 and int(s_view.shape[0]) == N_tot) or (
                        s_view.ndim == 2 and int(s_view.shape[0]) == N_tot and int(s_view.shape[1]) == 1
                    ):
                        d_e = np.array(d_view[r0:r1], order="C")
                        s_e = np.array(s_view[r0:r1], order="C")
                        return (fp8_e8m0_2d_values(d_e, s_e, self.elem, block_size=(1, int(d_view.shape[1])))
                                if self.kind == "fp8_e8m0_2d"
                                else fp8_f32_values(d_e, s_e, self.elem, scale_dtype=sd, block_size=self.block_size))
                    if s_view.ndim == 2:
                        sr, sc = int(s_view.shape[0]), int(s_view.shape[1])
                        if self.block_size is not None:
                            br, bc = int(self.block_size[0]), int(self.block_size[1])
                        elif sr > 0 and sc > 0 and N_tot % sr == 0 and int(d_view.shape[1]) % sc == 0:
                            br, bc = N_tot // sr, int(d_view.shape[1]) // sc
                        else:
                            br, bc = None, None
                        if (br is not None and br > 0 and bc is not None and bc > 0
                                and sr == (N_tot + br - 1) // br
                                and r0 % br == 0 and (r1 % br == 0 or r1 == N_tot)):
                            d_e = np.array(d_view[r0:r1], order="C")
                            s_e = np.array(s_view[r0 // br : (r1 + br - 1) // br], order="C")
                            return (fp8_e8m0_2d_values(d_e, s_e, self.elem, block_size=(br, bc))
                                    if self.kind == "fp8_e8m0_2d"
                                    else fp8_f32_values(d_e, s_e, self.elem, scale_dtype=sd, block_size=(br, bc)))
            # Bounded 1D row-gather fast path (indexed arrays, lists, or unaligned/strided slices):
            # gathers only d_view[idx] and matching block-row scales before dequantization (never copies full table).
            if rows is not None:
                N_tot = int(d_view.shape[0])
                K_tot = int(d_view.shape[1])
                idx_1d: np.ndarray | None = None
                if isinstance(rows, slice):
                    idx_1d = np.arange(*rows.indices(N_tot), dtype=np.int64)
                else:
                    raw_idx = np.asarray(rows)
                    if raw_idx.ndim == 1:
                        if raw_idx.dtype == np.bool_:
                            if raw_idx.shape[0] != N_tot:
                                raise IndexError(
                                    f"boolean index did not match indexed array along axis 0; "
                                    f"size of axis is {N_tot} but size of corresponding boolean axis is {raw_idx.shape[0]}"
                                )
                            idx_1d = np.flatnonzero(raw_idx).astype(np.int64, copy=False)
                        elif np.issubdtype(raw_idx.dtype, np.integer):
                            idx_1d = raw_idx.astype(np.int64, copy=False)
                if idx_1d is not None:
                    if idx_1d.size == 0:
                        return np.empty((0, K_tot), dtype=np.float32)
                    idx_norm = np.where(idx_1d < 0, idx_1d + N_tot, idx_1d)
                    if bool((idx_norm < 0).any() or (idx_norm >= N_tot).any()):
                        bad = int(idx_1d[np.flatnonzero((idx_norm < 0) | (idx_norm >= N_tot))[0]])
                        raise IndexError(f"index {bad} is out of bounds for axis 0 with size {N_tot}")
                    def _gather_rows(arr: np.ndarray, r_ix: np.ndarray) -> np.ndarray:
                        if e is None and isinstance(arr, np.memmap) and arr.ndim == 2:
                            from fitq.convert.mapped_rows import gather_mapped_rows
                            return np.ascontiguousarray(gather_mapped_rows(arr, r_ix))
                        return np.array(arr[r_ix], order="C")

                    if s_view.size == 1 and self.kind != "fp8_e8m0_2d":
                        d_e = _gather_rows(d_view, idx_norm)
                        s_e = np.array(s_view, order="C")
                        return fp8_f32_values(d_e, s_e, self.elem, scale_dtype=sd, block_size=self.block_size)
                    if (s_view.ndim == 1 and int(s_view.shape[0]) == N_tot) or (
                        s_view.ndim == 2 and int(s_view.shape[0]) == N_tot and int(s_view.shape[1]) == 1
                    ):
                        d_e = _gather_rows(d_view, idx_norm)
                        s_e = _gather_rows(s_view, idx_norm)
                        return (fp8_e8m0_2d_values(d_e, s_e, self.elem, block_size=(1, K_tot))
                                if self.kind == "fp8_e8m0_2d"
                                else fp8_f32_values(d_e, s_e, self.elem, scale_dtype=sd, block_size=self.block_size))
                    if s_view.ndim == 2:
                        sr, sc = int(s_view.shape[0]), int(s_view.shape[1])
                        if self.block_size is not None:
                            br, bc = int(self.block_size[0]), int(self.block_size[1])
                        elif sr > 0 and sc > 0 and N_tot % sr == 0 and K_tot % sc == 0:
                            br, bc = N_tot // sr, K_tot // sc
                        else:
                            br, bc = None, None
                        if (br is not None and br > 0 and bc is not None and bc > 0
                                and sr == (N_tot + br - 1) // br
                                and sc == (K_tot + bc - 1) // bc):
                            d_e = _gather_rows(d_view, idx_norm)
                            s_e = _gather_rows(s_view, idx_norm // br)
                            return (fp8_e8m0_2d_values(d_e, s_e, self.elem, block_size=(1, bc))
                                    if self.kind == "fp8_e8m0_2d"
                                    else fp8_f32_values(d_e, s_e, self.elem, scale_dtype=sd, block_size=(1, bc)))
            d_e = np.array(d_view, order="C")
            s_e = np.array(s_view, order="C")
            if self.kind == "fp8_e8m0_2d":
                v = fp8_e8m0_2d_values(d_e, s_e, self.elem, block_size=self.block_size)
            else:
                v = fp8_f32_values(d_e, s_e, self.elem, scale_dtype=sd, block_size=self.block_size)
            if rows is not None:
                return v[rows] if isinstance(rows, slice) else v[np.asarray(rows, dtype=np.int64)]
            return v
        if self.kind == "mxfp8":
            # The LUT gather owns its output, so the input maps only need
            # to live through the synchronous decode.
            d, s, _ = self._raw_arrays(e, rows)
            return mxfp8_values(d, s, self.elem)
        d, s, ts = self.raw_bytes(e, rows)
        return values(self.kind, d, s, ts, self.elem, block_size=self.block_size)

    def all_values(self) -> np.ndarray:
        """fp32 values of the whole tensor in its logical shape"""
        if self.experts is None:
            return self.values()
        out = np.empty(self.shape, dtype=np.float32)
        for e in range(self.experts):
            out[e] = self.values(e)
        return out


GATE_UP_ROWS = ("stacked", "interleaved")   # settings architecture.experts.gate_up_rows


def gate_up_order(n2: int, rows: str) -> np.ndarray | None:
    """the checkpoint rows of a fused gate_up [2I, D] in the order of the module's gate_up_proj (gate rows first, then
    up rows): None for 'stacked' (as stored); 'interleaved' (Inkling-2: row 2i = gate i, 2i + 1 = up i; transformers'
    Interleave(dim=1) at load) -> 0, 2, 4, ..., 1, 3, 5, ..."""
    if rows not in GATE_UP_ROWS:
        raise BlockFPError(f"architecture.experts.gate_up_rows {rows!r}; one of {GATE_UP_ROWS}")
    if rows == "stacked":
        return None
    if n2 % 2:
        raise BlockFPError(f"interleaved gate_up with an odd row count {n2}")
    return np.concatenate([np.arange(0, n2, 2), np.arange(1, n2, 2)])


def _memmap(h: dict) -> np.ndarray:
    """read-only map of one tensor's shipped bytes (header entry with 'file' and 'base')"""
    a, b = h["data_offsets"]
    dt_map = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}
    dt = np.dtype(dt_map.get(h["dtype"], np.uint8))
    if (b - a) % dt.itemsize:
        raise BlockFPError(f"{h['file']}: {b - a} bytes is not a whole number of {h['dtype']} items")
    return np.memmap(h["file"], dtype=dt, mode="r", offset=h["base"] + a, shape=((b - a) // dt.itemsize,)
                     ).reshape(h["shape"])


def normalize_packed_nvfp4(headers: dict, cfg: dict) -> None:
    """Expose compressed-tensors NVFP4 payloads as logical weights using only header metadata."""
    quant = cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config")
    if not isinstance(quant, dict) or "nvfp4-pack-quantized" not in (quant.get("format"), quant.get("moe_quant_format")):
        return
    for key in [k for k in headers if k.endswith(".weight_packed")]:
        name = key.removesuffix("_packed")
        if name in headers:
            raise BlockFPError(f"{key}: conflicting tensor {name}")
        w = headers[key]
        scale = headers.get(name + "_scale", {})
        den = headers.get(name + "_global_scale", {})
        shape = w["shape"]
        if (w["dtype"] != "U8" or len(shape) != 2 or shape[-1] % 8 or scale.get("dtype") != "F8_E4M3"
                or scale.get("shape") != [shape[0], shape[1] // 8]):
            raise BlockFPError(f"{key}: expected U8 matrix with one E4M3 scale per 16 values")
        if den.get("dtype") != "F32" or den.get("shape") not in ([], [1]):
            raise BlockFPError(f"{key}: expected F32 scalar weight_global_scale")
        headers[name] = dict(headers.pop(key), packed_nvfp4=key)


def _parse_one(n: str, kind: str, headers: dict, scale_key: str, scale_fmt: str | None = None) -> tuple[BlockSource, set]:
    """Validate and construct one BlockSource (nvfp4 or mxfp8) + its companion names from safetensors headers."""
    if n not in headers:
        raise BlockFPError(f"{n}: listed as {kind} but not in the checkpoint")
    if scale_key not in headers:
        raise BlockFPError(f"{n}: missing companion {scale_key}")
    w, s = headers[n], headers[scale_key]
    has_ad = [n + "_amax" in headers, n + "_outer_scale_denominator" in headers]
    has_s2 = (n + "_scale_2") in headers
    comp = {scale_key}
    if kind == "nvfp4":
        if scale_fmt is not None and scale_fmt not in ("amax_denominator", "scale_2"):
            raise BlockFPError(f"{n}: NVFP4 weight_scale_format {scale_fmt!r}, only 'amax_denominator' or 'scale_2' is read")
        use_s2 = (scale_fmt == "scale_2") or (scale_fmt is None and has_s2 and not any(has_ad))
        global_key = n + "_global_scale"
        if w.get("packed_nvfp4"):
            if has_s2 or any(has_ad):
                raise BlockFPError(f"{n}: conflicting NVFP4 global scales")
            comp.add(global_key)
            input_key = n.removesuffix(".weight") + ".input_global_scale"
            if input_key in headers:
                comp.add(input_key)
        elif use_s2:
            if not has_s2:
                raise BlockFPError(f"{n}: NVFP4 (scale_2) needs {n}_scale_2")
            comp.add(n + "_scale_2")
        else:
            if not all(has_ad):
                raise BlockFPError(f"{n}: NVFP4 needs {n}_amax and {n}_outer_scale_denominator")
            comp |= {n + "_amax", n + "_outer_scale_denominator"}
        if w["dtype"] != "U8" or s["dtype"] != "F8_E4M3":
            raise BlockFPError(f"{n}: NVFP4 expects U8 values and F8_E4M3 scales, got {w['dtype']} / {s['dtype']}")
        elem, cols = None, w["shape"][-1] * 2
    elif kind == "mxfp4":
        if any(has_ad) or has_s2:
            raise BlockFPError(f"{n}: MXFP4 must not have amax / outer_scale_denominator / scale_2 companions")
        if w["dtype"] not in FP4_PACKED_DTYPES or s["dtype"] not in E8M0_DTYPES:
            raise BlockFPError(f"{n}: MXFP4 expects U8 / I8 packed values and U8 / F8_E8M0 scales, got {w['dtype']} / {s['dtype']}")
        elem, cols = None, w["shape"][-1] * 2
    else:
        if any(has_ad) or has_s2:
            raise BlockFPError(f"{n}: MXFP8 must not have amax / outer_scale_denominator / scale_2 companions")
        if w["dtype"] not in ELEM_DTYPE or s["dtype"] not in E8M0_DTYPES:
            raise BlockFPError(f"{n}: MXFP8 expects F8_E4M3 / F8_E5M2 values and U8 / F8_E8M0 (E8M0) scales, got "
                               f"{w['dtype']} / {s['dtype']}")
        elem, cols = ELEM_DTYPE[w["dtype"]], w["shape"][-1]
    ws, ss = list(w["shape"]), list(s["shape"])
    if len(ws) not in (2, 3) or len(ss) != len(ws) or ss[:-1] != ws[:-1] or ss[-1] <= 0 or cols % ss[-1]:
        raise BlockFPError(f"{scale_key}: shape {ss} does not divide the values' logical shape {ws[:-1] + [cols]}")
    if cols // ss[-1] != BLOCK[kind]:
        raise BlockFPError(f"{scale_key}: stored block 1 x {cols // ss[-1]}, {kind} is 1 x {BLOCK[kind]}")
    shape = tuple(ws[:-1]) + (cols,)
    scales = None
    if kind == "nvfp4":
        E = shape[0] if len(shape) == 3 else 1
        if global_key in comp:
            for key in comp - {scale_key}:
                h = headers[key]
                if h["dtype"] != "F32" or h["shape"] not in ([], [1]):
                    raise BlockFPError(f"{key}: expected an F32 scalar")
            # compressed-tensors stores the quantization multiplier, not its reciprocal.
            den = _memmap(headers[global_key]).item()
            scales = (tensor_scale(1, den, global_key),) * E
        elif use_s2:
            s2 = headers[n + "_scale_2"]
            if s2["dtype"] != "F32" or s2["shape"] not in ([E], [1], []):
                raise BlockFPError(f"{n}: {n}_scale_2 expects F32 [{E}] or [1]/[], got {s2['dtype']} {s2['shape']}")
            arr = np.array(_memmap(s2), dtype=np.float32).reshape(-1)
            if arr.size == 1 and E > 1:
                arr = np.broadcast_to(arr, (E,))
            scales = tuple(tensor_scale(arr[e], 1.0, f"{n} expert {e}") for e in range(E))
        else:
            am, dn = headers[n + "_amax"], headers[n + "_outer_scale_denominator"]
            if am["dtype"] != "F32" or am["shape"] != [E] or dn["dtype"] != "F32" or dn["shape"] not in ([1], []):
                raise BlockFPError(f"{n}: amax F32 [{E}] and outer_scale_denominator F32 [1] expected, got "
                                   f"{am['dtype']} {am['shape']} / {dn['dtype']} {dn['shape']}")
            a = np.array(_memmap(am), dtype=np.float32).reshape(-1)
            d = np.array(_memmap(dn), dtype=np.float32).reshape(-1)
            scales = tuple(tensor_scale(a[e], d[0], f"{n} expert {e}") for e in range(E))
    raw = {k: headers[k] for k in (n,) + tuple(sorted(comp))}
    return BlockSource(n, kind, elem, shape, raw, scales, scale_name=scale_key), comp


_ORPHAN_SCALE_SUFFIXES = (
    ".qscale_weight",
    ".weight_scale", "_weight_scale", ".weight_scale_2", "_weight_scale_2",
    ".weight_scale_inv", "_scale_inv", "_weight_amax", "_weight_outer_scale_denominator",
)
_ACTIVATION_SCALE_SUFFIXES = (".input_scale", ".k_scale", ".v_scale", "_input_scale")
_FP8_FLOAT_SCALE_DTYPES = ("F32", "F16", "BF16")


def _config_weight_block_size(model_dir) -> tuple[int, int] | None:
    """Read optional ``quantization_config.weight_block_size`` ([br, bc]) from model_dir/config.json."""
    if model_dir is None:
        return None
    p = Path(model_dir) / "config.json"
    if not p.is_file():
        return None
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    qcfg = cfg.get("quantization_config")
    if not isinstance(qcfg, dict) and isinstance(cfg.get("text_config"), dict):
        qcfg = cfg["text_config"].get("quantization_config")
    if isinstance(qcfg, dict):
        wbs = qcfg.get("weight_block_size")
        if isinstance(wbs, (list, tuple)) and len(wbs) == 2 and all(isinstance(x, int) and x > 0 for x in wbs):
            return (int(wbs[0]), int(wbs[1]))
    return None


def _parse_fp8_f32(
    n: str,
    headers: dict,
    scale_key: str,
    block_size: tuple[int, int] | None = None,
    *, tp_size=1,
) -> tuple[BlockSource, set]:
    """Validate and construct a read-only BlockSource for standard HF FP8 weight + F32/F16/BF16 scale/scale_inv."""
    w, s = headers[n], headers[scale_key]
    elem = ELEM_DTYPE[w["dtype"]]
    shape = tuple(int(d) for d in w["shape"])
    if len(shape) not in (2, 3):
        raise BlockFPError(f"{n}: FP8 weight expects 2D or 3D shape, got {list(shape)}")
    s_shape = tuple(int(d) for d in (s.get("shape") or ()))
    N, K = shape[-2], shape[-1]
    # Strip leading expert axis when 3D weight has per-expert scales ([E], [E, N], [E, sr, sc])
    s_mat = s_shape[1:] if (len(shape) == 3 and len(s_shape) >= 1 and s_shape[0] == shape[0] and (len(s_shape) > 1 or shape[0] > 1)) else s_shape
    scale_rows = None
    eff_bs: tuple[int, int] | None = None
    if len(s_mat) == 2 and s_mat != (1, 1) and s_mat != (N, 1):
        sr, sc = s_mat
        if sr <= 0 or sc <= 0 or sr > N or sc > K:
            raise BlockFPError(f"{n}: FP8 scale {scale_key} shape {list(s_shape)} incompatible with weight {list(shape)}")
        if block_size is not None:
            br, bc = block_size
            # Fused QKV can concatenate independently block-scaled TP shards.
            # Subdivide the scale grid at shard boundaries, leaving FP8 data intact.
            eff_bs = block_size
            if (len(shape) == 2 and n.endswith(".qkv_proj.weight") and isinstance(tp_size, int)
                    and tp_size > 1 and N % tp_size == 0 and sr != (N + br - 1) // br
                    and sr == tp_size * ((N // tp_size + br - 1) // br) and sc == (K + bc - 1) // bc):
                shard = N // tp_size
                step = int(np.gcd(shard, br))
                scale_rows = tuple((r // shard) * (sr // tp_size) + (r % shard) // br for r in range(0, N, step))
                eff_bs = (step, bc)
            elif sr != (N + br - 1) // br or sc != (K + bc - 1) // bc:
                raise BlockFPError(
                    f"{n}: FP8 scale {scale_key} shape {list(s_shape)} does not match weight {list(shape)} "
                    f"with config weight_block_size={list(block_size)}"
                )
        else:
            if N % sr != 0 or K % sc != 0:
                raise BlockFPError(
                    f"{n}: 2D FP8 block scale {scale_key} shape {list(s_shape)} does not evenly divide "
                    f"weight {list(shape)} and config.json has no quantization_config.weight_block_size"
                )
            eff_bs = (N // sr, K // sc)
    comp = {scale_key}
    raw = {n: w, scale_key: s}
    return BlockSource(n, "fp8_f32", elem, shape, raw, None, scale_name=scale_key, block_size=eff_bs, scale_rows=scale_rows), comp


def _parse_fp8_e8m0_2d(
    n: str,
    headers: dict,
    scale_key: str,
    block_size: tuple[int, int] | None = None,
) -> tuple[BlockSource, set]:
    """Validate and construct a read-only BlockSource for 2D block-scaled FP8 + OCP E8M0 (e.g. DeepSeek-V4.1 [32,32])."""
    w, s = headers[n], headers[scale_key]
    elem = ELEM_DTYPE[w["dtype"]]
    shape = tuple(int(d) for d in w["shape"])
    if len(shape) not in (2, 3):
        raise BlockFPError(f"{n}: fp8_e8m0_2d expects 2D or 3D shape, got {list(shape)}")
    s_shape = tuple(int(d) for d in (s.get("shape") or ()))
    N, K = shape[-2], shape[-1]
    s_mat = s_shape[1:] if (len(shape) == 3 and len(s_shape) == 3 and s_shape[0] == shape[0]) else s_shape
    if len(s_mat) != 2:
        raise BlockFPError(f"{n}: fp8_e8m0_2d expects 2D scale matrix, got {list(s_shape)} for {list(shape)}")
    sr, sc = s_mat
    if sr <= 0 or sc <= 0 or sr > N or sc > K:
        raise BlockFPError(f"{n}: fp8_e8m0_2d scale {scale_key} shape {list(s_shape)} incompatible with {list(shape)}")
    if block_size is not None:
        br, bc = block_size
        if sr != (N + br - 1) // br or sc != (K + bc - 1) // bc:
            raise BlockFPError(
                f"{n}: fp8_e8m0_2d scale {scale_key} shape {list(s_shape)} does not match weight {list(shape)} "
                f"with weight_block_size={list(block_size)}"
            )
        eff_bs = block_size
    else:
        if N % sr != 0 or K % sc != 0:
            raise BlockFPError(
                f"{n}: 2D E8M0 scale {scale_key} shape {list(s_shape)} does not evenly divide weight {list(shape)} "
                f"and config.json has no quantization_config.weight_block_size"
            )
        eff_bs = (N // sr, K // sc)
    comp = {scale_key}
    raw = {n: w, scale_key: s}
    return BlockSource(n, "fp8_e8m0_2d", elem, shape, raw, None, scale_name=scale_key, block_size=eff_bs), comp


def sources(headers: dict, groups: dict) -> tuple[dict, set]:
    """({weight name: BlockSource}, companion names) of a checkpoint: headers = {tensor name: header entry with 'base'
    and 'file'} of every shard, groups = quant_groups(). Refuses (naming the tensor): a listed weight missing, wrong
    dtypes, shapes that do not divide, a stored block other than 1 x 16 (NVFP4) / 1 x 32 (MXFP8), NVFP4 without
    amax_denominator or scale_2 scales, MXFP8 with them, and a companion tensor of no listed weight."""
    out, comp = {}, set()
    for n, g in sorted(groups.items()):
        kind = TRANSFORMS[g["weight_transform"]]
        if n not in headers:
            raise BlockFPError(f"{n}: listed in hf_quant_config.json ({g['weight_transform']}) but not in the checkpoint")
        bs, c = _parse_one(n, kind, headers, n + "_scale", scale_fmt=g.get("weight_scale_format"))
        out[n] = bs
        comp |= c
    orphans = sorted(k for k in headers if k.endswith(_ORPHAN_SCALE_SUFFIXES) and k not in comp)
    if orphans:
        raise BlockFPError(f"companion tensor(s) of no block-scaled weight listed in hf_quant_config.json: {orphans[:3]}")
    return out, comp


def normalize_packed_mxfp4(headers: dict, model_dir, weight_map: dict | None = None) -> None:
    """Expose compressed-tensors MXFP4 .weight_packed as .weight to the planner and loader.

    Only the logical key changes. BlockSource reads the original bytes by shard and offset.
    Other packed formats (including integer quantization) can use the same suffix.
    """
    packed = [n for n in headers if n.endswith(".weight_packed")]
    if not packed:
        return
    config = Path(model_dir) / "config.json"
    if not config.is_file():
        return
    cfg = json.loads(config.read_text(encoding="utf-8"))
    quant = cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config")
    if not isinstance(quant, dict) or quant.get("format") != "mxfp4-pack-quantized":
        return
    for name in packed:
        logical = name.removesuffix("_packed")
        if logical in headers or (weight_map is not None and logical in weight_map):
            raise BlockFPError(f"{name}: conflicting tensor {logical}")
        if len(headers[name]["shape"]) not in (2, 3):
            raise BlockFPError(f"{name}: expected a matrix or stack of matrices")
        _parse_one(name, "mxfp4", headers, logical + "_scale")
        headers[logical] = headers.pop(name)
        if weight_map is not None:
            weight_map[logical] = weight_map.pop(name)


def block_scale_name(name: str, headers: dict) -> str | None:
    """Scale tensor of a block-scaled weight (what ``discover_sources`` reads as a BlockSource), else None. Header only."""
    h = headers[name]
    if len(h.get("shape") or ()) not in (2, 3) or h["dtype"] not in (*ELEM_DTYPE, *FP4_PACKED_DTYPES):
        return None
    base = name.removesuffix(".weight")
    cands = (name + "_scale_inv", name + "_scale", base + ".scale", base + ".qscale_weight")
    ok_dtypes = (*E8M0_DTYPES, "F8_E4M3") if h["dtype"] in FP4_PACKED_DTYPES else None
    return next((c for c in cands if c in headers and (ok_dtypes is None or headers[c]["dtype"] in ok_dtypes)), None)


def discover_sources(headers: dict, model_dir, *, tp_size=1) -> tuple[dict, set]:
    """Model-agnostic block-scaled source discovery:
      1. If hf_quant_config.json has parameter_groups (e.g. Thinking Machines' Inkling-2-Mini), use sources().
      2. Otherwise auto-discover NVFP4 (U8 + F8_E4M3 _scale + F32 _scale_2 or _amax/_outer_scale_denominator),
         MXFP8 (F8_E4M3/F8_E5M2 + U8/F8_E8M0 _scale or .scale), and standard HF FP8 (F8_E4M3/F8_E5M2 +
         F32/F16/BF16 _scale_inv or _scale).
    Refuses malformed/orphan scale companions with BlockFPError naming the tensor."""
    groups = quant_groups(model_dir)
    if groups:
        return sources(headers, groups)
    if any(k.endswith(".weight_packed") for k in headers):
        config = Path(model_dir) / "config.json"
        if config.is_file():
            headers = headers.copy()
            normalize_packed_nvfp4(headers, json.loads(config.read_text(encoding="utf-8")))
    cfg_bs = _config_weight_block_size(model_dir)
    out, comp = {}, set()
    for n in sorted(headers):
        h = headers[n]
        dt = h["dtype"]
        if len(h.get("shape") or ()) not in (2, 3):
            continue
        # Candidate NVFP4 (U8 + F8_E4M3) or MXFP4 (U8/I8 + U8/F8_E8M0, block 1x32)
        if dt in FP4_PACKED_DTYPES:
            cands = [n + "_scale"]
            if n.endswith(".weight"):
                cands.append(n[:-len(".weight")] + ".scale")
            sk = next((c for c in cands if c in headers), None)
            if sk is not None:
                sdt = headers[sk]["dtype"]
                if dt == "U8" and sdt == "F8_E4M3":
                    bs, c = _parse_one(n, "nvfp4", headers, sk)
                    out[n] = bs
                    comp |= c
                    continue
                if sdt in E8M0_DTYPES:
                    bs, c = _parse_one(n, "mxfp4", headers, sk)
                    out[n] = bs
                    comp |= c
                    continue
        # Candidate MXFP8 (1x32 E8M0), 2D E8M0 FP8 ([br, bc] E8M0), or standard HF FP8 (F32/F16/BF16 scale/scale_inv)
        if dt in ELEM_DTYPE:
            cands = [n + "_scale_inv", n + "_scale"]
            if n.endswith(".weight"):
                cands.extend(n[:-len(".weight")] + suffix for suffix in (".scale", ".qscale_weight"))
            sk = next((c for c in cands if c in headers), None)
            if sk is not None:
                sdt = headers[sk]["dtype"]
                if sdt in E8M0_DTYPES:
                    ws = list(h["shape"])
                    ss = list(headers[sk]["shape"])
                    if len(ss) == len(ws) and ss[:-1] == ws[:-1] and ss[-1] > 0 and ws[-1] == ss[-1] * BLOCK["mxfp8"]:
                        bs, c = _parse_one(n, "mxfp8", headers, sk)
                    else:
                        bs, c = _parse_fp8_e8m0_2d(n, headers, sk, block_size=cfg_bs)
                    out[n] = bs
                    comp |= c
                elif sdt in _FP8_FLOAT_SCALE_DTYPES:
                    bs, c = _parse_fp8_f32(n, headers, sk, block_size=cfg_bs, tp_size=tp_size)
                    out[n] = bs
                    comp |= c
                else:
                    raise BlockFPError(f"{n}: unsupported FP8 scale companion {sk} dtype {sdt!r}")
    # Treat FP8 activation/KV calibration scales (*.input_scale, *.k_scale, *.v_scale) as non-weight companions
    for k in sorted(headers):
        if k not in out and k.endswith(_ACTIVATION_SCALE_SUFFIXES):
            comp.add(k)
    # Optional MXFP8 weight calibration scales (*.qscale_weight) paired with 2D/3D full-precision float weights
    # (some BF16-core checkpoints ship unused calibration scales alongside BF16 weights).
    for k in sorted(headers):
        if k not in out and k not in comp and k.endswith(".qscale_weight"):
            wk = k[: -len(".qscale_weight")] + ".weight"
            wh = headers.get(wk)
            if (
                wh is not None
                and wh.get("dtype") in ("BF16", "F16", "F32")
                and len(wh.get("shape") or ()) in (2, 3)
                and headers[k].get("dtype") in (*E8M0_DTYPES, *_FP8_FLOAT_SCALE_DTYPES)
            ):
                comp.add(k)
    orphans = sorted(k for k in headers if k.endswith(_ORPHAN_SCALE_SUFFIXES) and k not in comp)
    if orphans:
        raise BlockFPError(f"orphan block-scaled companion tensor(s) with no matching weight: {orphans[:3]}")
    return out, comp
