# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Exact records of block-scaled FP8 / FP4 weights (FORMAT.md 1.3.1): the shipped bytes and their scale, never BF16.

The weight is an ``exact`` record with the extra key ``block_float`` = {"format", "block": [rows, columns], "scale"}; the
scale is an ``exact`` record of its own. The form of the manifest is defined here and nowhere else in this package."""
from __future__ import annotations

import math

import numpy as np

from fitq.format.blockfp import E2M1, E8M0, ELEM, ELEM_DTYPE, FP4_PACKED_DTYPES, BlockFPError, _memmap
from fitq.format.header import HxFormatError, _int

KEY = "block_float"
FEATURE = "exact_block_float"
FORMATS = {"fp8": tuple(ELEM_DTYPE), "fp4": FP4_PACKED_DTYPES}      # format -> record dtypes of the weight
SCALE_DTYPES = ("F8_E8M0", "U8", "F32", "F16", "BF16")              # one byte: E8M0
_STEP = 64 << 20                                                    # decoded bytes per row block


def shape_of(e: dict) -> list[int]:
    """The logical shape of an exact record: two FP4 elements are one stored byte."""
    if KEY in e and e[KEY]["format"] == "fp4":
        return [e["shape"][0], 2 * e["shape"][1]]
    return list(e["shape"])


def _grid(e: dict) -> tuple[int, int]:
    (n, k), (br, bc) = shape_of(e), e[KEY]["block"]
    return -(-n // br), -(-k // bc)


def scales(tensors: dict, skipped=()) -> dict[str, str]:
    """{scale record: its weight} of a manifest's block-scaled exact records, without the ``skipped`` ones."""
    return {e[KEY]["scale"]: n for n, e in tensors.items() if isinstance(e, dict) and KEY in e and n not in skipped}


def with_feature(meta: dict, entries: dict) -> dict:
    """``meta`` with the required feature when a record needs it; the same object otherwise."""
    if not any(KEY in e for e in entries.values()):
        return meta
    return {**meta, "required_features": sorted({*(meta.get("required_features") or ()), FEATURE})}


def check(tensors: dict, meta: dict, what: str, *, skipped=()) -> None:
    """Refuse a manifest whose block-scaled exact records and required feature break the format. ``skipped``: names of
    records that the reader doesn't know and the caller doesn't need. They are not checked, only counted for the feature."""
    seen: set[str] = set()
    count = 0
    for name, e in tensors.items():
        if not isinstance(e, dict) or KEY not in e:
            continue
        count += 1
        if name in skipped:
            continue
        b, at = e[KEY], f"{what}: {name}.{KEY}"
        if e.get("kind") != "exact" or not isinstance(b, dict) or set(b) != {"format", "block", "scale"}:
            raise HxFormatError(f"{at}: an object with exactly format, block and scale on an exact record, got {b!r}")
        if not isinstance(b["format"], str) or e["dtype"] not in FORMATS.get(b["format"], ()):
            raise HxFormatError(f"{at}: format {b['format']!r} with dtype {e['dtype']!r}; known: {FORMATS}")
        if not (isinstance(b["block"], list) and len(b["block"]) == 2 and all(_int(x) and x > 0 for x in b["block"])):
            raise HxFormatError(f"{at}: block {b['block']!r} is not [rows, columns], both positive")
        if len(e["shape"]) != 2 or min(e["shape"]) < 1:
            raise HxFormatError(f"{at}: needs a stored shape of two dimensions, got {e['shape']}")
        s = tensors.get(b["scale"]) if isinstance(b["scale"], str) else None
        if s is not None and b["scale"] in skipped:
            raise HxFormatError(f"{at}: scale {b['scale']!r} is a record unknown to this reader (needed)")
        if not isinstance(s, dict) or s.get("kind") != "exact" or KEY in s or s.get("dtype") not in SCALE_DTYPES:
            raise HxFormatError(f"{at}: scale {b['scale']!r} is not an exact record with a dtype of {SCALE_DTYPES}")
        if (s.get("role"), s.get("layer")) != (e["role"], e["layer"]):
            raise HxFormatError(f"{at}: scale {b['scale']!r} has another role or layer than its weight")
        if b["scale"] in seen:
            raise HxFormatError(f"{at}: scale {b['scale']!r} belongs to two weights")
        seen.add(b["scale"])
        if math.prod(s["shape"]) != math.prod(_grid(e)):
            raise HxFormatError(f"{at}: scale {b['scale']!r} has shape {s['shape']}, needs {math.prod(_grid(e))} "
                                f"elements for {shape_of(e)} in blocks of {b['block']}")
    if bool(count) != (FEATURE in (meta.get("required_features") or ())):
        raise HxFormatError(f"{what}: required feature {FEATURE!r} is {'missing' if count else 'set'}, with {count} "
                            f"record(s) that have {KEY!r}")


# ------------------------------------------------------------------------------------------------------------- values
def _scale_values(dtype: str, raw: np.ndarray) -> np.ndarray:
    if dtype in ("F8_E8M0", "U8"):
        return E8M0[raw]
    if dtype == "BF16":
        return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
    return raw.view("<f2" if dtype == "F16" else "<f4").astype(np.float32)


def values(name: str, e: dict, s: dict, data: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """fp32 [n, K] of n rows: ``data`` their stored bytes [n, S], ``scale`` the bytes of each row's scale row [n, *]."""
    if e[KEY]["format"] == "fp4":
        v = np.stack((E2M1[data & 15], E2M1[data >> 4]), axis=-1).reshape(len(data), 2 * data.shape[1])
    else:
        v = ELEM[ELEM_DTYPE[e["dtype"]]][data]
    f = np.repeat(_scale_values(s["dtype"], np.ascontiguousarray(scale)), e[KEY]["block"][1], axis=1)[:, :v.shape[1]]
    with np.errstate(over="ignore", invalid="ignore"):
        v = v * f
    if not np.isfinite(v).all():
        raise HxFormatError(f"{name}: a value of this block-scaled tensor is not finite")
    return v


def row_blocks(name: str, e: dict, s: dict, data: np.ndarray, scale: np.ndarray):
    """(first row, fp32 [n, K]) over a whole record, from its bytes and its scale's bytes."""
    n, k = shape_of(e)
    data, scale, step = data.reshape(n, -1), scale.reshape(_grid(e)[0], -1), max(1, _STEP // (4 * k))
    for a in range(0, n, step):
        rows = np.arange(a, min(n, a + step))
        yield a, values(name, e, s, data[rows], scale[rows // e[KEY]["block"][0]])


def decode(name: str, e: dict, s: dict, data: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """fp32 [N, K] of a whole record."""
    out = np.empty(shape_of(e), dtype=np.float32)
    for a, v in row_blocks(name, e, s, data, scale):
        out[a:a + len(v)] = v
    return out


def largest(dtype: str, raw: np.ndarray, fmt: str | None = None) -> float:
    """The largest magnitude among stored elements (``fmt``: of a weight) or scales; inf or nan if one is not finite."""
    if fmt == "fp4":
        return 6.0
    top = np.float32(0)
    for a in range(0, len(raw), _STEP):
        part = raw[a:a + _STEP]
        if fmt == "fp8":
            part = ELEM[ELEM_DTYPE[dtype]][np.flatnonzero(np.bincount(part, minlength=256))]
        else:
            part = _scale_values(dtype, part)
        top = np.maximum(top, np.abs(part).max())      # keeps a nan
    return float(top)


# ------------------------------------------------------------------------------------------------------------- source
def describe(src) -> dict | None:
    """The ``block_float`` value for a ``blockfp.BlockSource``; None for a layout this form cannot hold (stacks of
    matrices, a second scale as in NVFP4), which stays BF16 / FP32."""
    if src is None or len(src.shape) != 2 or src.kind not in ("mxfp4", "mxfp8", "fp8_e8m0_2d", "fp8_f32"):
        return None
    weight, scale = src.raw[src.name], src.scale_name or src.name + "_scale"
    grid, (n, k) = list(src.raw[scale]["shape"]), src.shape
    count = math.prod([len(src.scale_rows), *grid[1:]] if src.scale_rows else grid)
    if src.kind in ("mxfp4", "mxfp8"):
        block = (1, 32)
    else:   # without a two-dimensional scale: one for the tensor, or one per row
        block = src.block_size or ((n, k) if count == 1 else (1, k))
    d = {"format": "fp4" if src.kind == "mxfp4" else "fp8", "block": [int(x) for x in block], "scale": scale}
    e = {"dtype": weight["dtype"], "shape": list(weight["shape"]), KEY: d}
    ok = (e["dtype"] in FORMATS[d["format"]] and src.raw[scale]["dtype"] in SCALE_DTYPES
          and shape_of(e) == [n, k] and count == math.prod(_grid(e)))
    return d if ok else None


def shipped(src) -> dict | None:
    """``describe(src)`` if every value of the source is finite in fp32, else None."""
    d = describe(src)
    if d is None:
        return None
    w, s = src.raw[src.name], src.raw[d["scale"]]
    top = [largest(w["dtype"], _memmap(w).reshape(-1).view(np.uint8), d["format"]),
           largest(s["dtype"], _memmap(s).reshape(-1).view(np.uint8))]
    if not np.isfinite(top).all():
        return None
    if math.prod(top) >= float(np.finfo(np.float32).max):   # the two maxima need not meet: look at the products
        try:
            return d if np.isfinite(src.values()).all() else None
        except BlockFPError:
            return None
    return d


def records(src, role: str, d: dict | None, *, stream: bool = True) -> list:
    """The exact records of a weight and its scale for ``d`` = :func:`shipped` of it ([] for None): the shipped bytes,
    read from their files while writing (``stream``) or held in memory.

    A scale whose blocks start again inside the matrix (concatenated tensor-parallel parts) is stored on the finer
    regular grid, with repeated rows; the values are the same."""
    import torch
    from fitq.format.records import ExactTensor
    from fitq.format.writer import DiskPartRef, ExactStream

    out: list = []
    for name, bf in ((src.name, d), (d["scale"], None)) if d else ():
        h = src.raw[name]
        a, b = h["data_offsets"]
        rows = src.scale_rows if bf is None else None
        if stream and not rows:
            out.append(ExactStream(name, role, tuple(h["shape"]), DiskPartRef(str(h["file"]), b - a, h["base"] + a), h["dtype"], bf))
        else:
            t = _memmap(h)
            out.append(ExactTensor(name, torch.from_numpy(np.array(t[list(rows)] if rows else t)), role, h["dtype"], bf))
    return out
