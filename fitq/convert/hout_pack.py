# SPDX-License-Identifier: Apache-2.0
"""Bit-exact lossless upper-triangle packing and safetensors I/O for ``H_out`` statistics."""
from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fitq.convert.hout import HOUT_DENSE_TRIU_KEY
from fitq.convert.hout_plan import _BLOCK_LAYOUT as EXPERT_BLOCK_LAYOUT, _BLOCKS as EXPERT_BLOCK_KEYS
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.sources import file_sha256, pathfree

HOUT_SAFETENSORS_FORMAT = "fitq-hout-safetensors/1"
ENCODING_RAW = "raw"
ENCODING_FP32_TRIU_U32 = "fp32_triu_rowmajor_u32_v1"
ENCODING_FP32_BLOCK_TRIU_U32 = "fp32_block_triu_rowmajor_u32_v1"

_LAYER_PT_RE = re.compile(r"^layer(\d+)\.pt$")
_LAYER_ST_RE = re.compile(r"^layer-(\d+)\.safetensors$")

_TORCH_DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.float64: "float64",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.int64: "int64",
    torch.int32: "int32",
    torch.int16: "int16",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.bool: "bool",
}

_MANIFEST_MIRROR_KEYS: tuple[str, ...] = (
    "builder",
    "version",
    "model",
    "text",
    "rows",
    "seq_len",
    "seed",
    "rows_sha256",
    "row0",
    "labels",
    "labels_k",
    "arithmetic",
    "arith",
    "position_weights",
    "kl_mask_sha256",
    "valid_mask_sha256",
    "domain_weight_sha256",
    "width_map_sha256",
    "router_jacobian",
    "estimator",
    "probes",
    "ce_sampled",
    "ce_sampled_mtp",
    "commit",
    "commits",
    "code_sha256",
)


class HoutPackError(ValueError):
    """Hard refusal for non-finite, malformed, mismatched, or corrupted ``H_out`` payloads."""


_FINITE_CHECK_CHUNK_ELEMS = 1 << 20


def assert_finite_tensor(t: torch.Tensor, name: str = "tensor") -> None:
    """Reject any floating-point or complex tensor containing NaN or Inf."""
    if not isinstance(t, torch.Tensor):
        raise HoutPackError(f"{name}: expected torch.Tensor, got {type(t).__name__}")
    if not (t.is_floating_point() or t.is_complex()):
        return
    if t.dtype == torch.float32 and t.device.type == "cpu" and t.is_contiguous() and not t.is_neg():
        # H_out shards normally arrive as contiguous CPU FP32. Scan a view
        # so temporary masks stay bounded regardless of the Hessian size.
        values = t.detach().numpy().reshape(-1)
        step = _FINITE_CHECK_CHUNK_ELEMS
        finite = all(np.isfinite(values[a : a + step]).all() for a in range(0, values.size, step))
    else:
        finite = bool(torch.isfinite(t).all().item())
    if not finite:
        raise HoutPackError(f"{name}: non-finite value (NaN or Inf) rejected")


def _tensor_to_le_uint8_view(t: torch.Tensor) -> np.ndarray:
    """Return a 1-D contiguous little-endian ``uint8`` view of ``t`` on CPU."""
    tc = t.detach().cpu().contiguous()
    if tc.dtype == torch.bfloat16:
        arr = tc.view(torch.uint16).numpy()
    elif tc.dtype == torch.bool:
        arr = tc.to(torch.uint8).numpy()
    else:
        arr = tc.numpy()
    if arr.dtype.byteorder == ">" or (arr.dtype.byteorder == "=" and np.little_endian is False):
        arr = np.ascontiguousarray(arr.astype(arr.dtype.newbyteorder("<")))
    return arr.reshape(-1).view(np.uint8)


def canonical_tensor_sha256(t: torch.Tensor) -> str:
    """Compute SHA-256 of canonical contiguous little-endian raw tensor bytes."""
    raw = _tensor_to_le_uint8_view(t)
    h = hashlib.sha256()
    step = 4 << 20
    n = int(raw.size)
    for off in range(0, n, step):
        h.update(raw[off : off + step].tobytes())
    return h.hexdigest()


def is_bitwise_symmetric_fp32(t: torch.Tensor, *, tile: int = 1024, name: str = "tensor") -> bool:
    """Return True iff ``t`` is a finite square FP32 matrix with exact bitwise ``uint32`` off-diagonal symmetry.

    Comparing raw ``uint32`` bit patterns guarantees signed-zero mismatches (``+0.0`` vs ``-0.0``)
    do NOT falsely pass symmetry checks.
    """
    assert_finite_tensor(t, name)
    if t.ndim != 2 or t.dtype != torch.float32:
        return False
    n, m = int(t.shape[0]), int(t.shape[1])
    if n <= 0 or n != m:
        return False
    arr = t.detach().cpu().contiguous().numpy().view(np.uint32)
    step = max(1, int(tile))
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        diag = arr[i0:i1, i0:i1]
        if not np.array_equal(diag, diag.T):
            return False
        for j0 in range(i1, n, step):
            j1 = min(n, j0 + step)
            if not np.array_equal(arr[i0:i1, j0:j1], arr[j0:j1, i0:i1].T):
                return False
    return True


def pack_fp32_triu_rowmajor(t: torch.Tensor, *, name: str = "tensor") -> torch.Tensor:
    """Pack a finite square FP32 matrix into inclusive row-major upper triangle ``[n*(n+1)//2]`` by bit copy."""
    assert_finite_tensor(t, name)
    if t.ndim != 2 or t.dtype != torch.float32 or int(t.shape[0]) != int(t.shape[1]) or int(t.shape[0]) <= 0:
        raise HoutPackError(f"{name}: expected non-empty square FP32 matrix, got {t.dtype} {tuple(t.shape)}")
    n = int(t.shape[0])
    src_u32 = t.detach().cpu().contiguous().numpy().view(np.uint32)
    out_u32 = np.empty((n * (n + 1) // 2,), dtype=np.uint32)
    off = 0
    for i in range(n):
        k = n - i
        out_u32[off : off + k] = src_u32[i, i:]
        off += k
    return torch.from_numpy(out_u32.view(np.float32))


def unpack_fp32_triu_rowmajor(
    packed: torch.Tensor,
    n: int,
    *,
    tile: int = 1024,
    name: str = "tensor",
) -> torch.Tensor:
    """Reconstruct ``[n, n]`` FP32 matrix from inclusive row-major upper triangle by exact ``uint32`` bit copy."""
    assert_finite_tensor(packed, name)
    ni = int(n)
    if ni <= 0:
        raise HoutPackError(f"{name}: invalid square dimension {ni}")
    expect = ni * (ni + 1) // 2
    if packed.ndim != 1 or packed.dtype != torch.float32 or int(packed.numel()) != expect:
        raise HoutPackError(
            f"{name}: expected 1-D float32 tensor of length {expect} for dim {ni}, "
            f"got {packed.dtype} {tuple(packed.shape)}"
        )
    src_u32 = packed.detach().cpu().contiguous().numpy().view(np.uint32)
    out_u32 = np.empty((ni, ni), dtype=np.uint32)
    off = 0
    for i in range(ni):
        k = ni - i
        out_u32[i, i:] = src_u32[off : off + k]
        off += k
    step = max(1, int(tile))
    for i0 in range(0, ni, step):
        i1 = min(ni, i0 + step)
        sub = out_u32[i0:i1, i0:i1]
        for r_i in range(1, i1 - i0):
            sub[r_i, :r_i] = sub[:r_i, r_i]
        for j0 in range(i1, ni, step):
            j1 = min(ni, j0 + step)
            out_u32[j0:j1, i0:i1] = out_u32[i0:i1, j0:j1].T
    return torch.from_numpy(out_u32.view(np.float32))


def reconstructed_triu_sha256(packed: torch.Tensor, n: int, *, name: str = "tensor") -> str:
    """Stream exact SHA-256 of canonical contiguous ``[n, n]`` bytes from 1-D packed upper triangle."""
    assert_finite_tensor(packed, name)
    ni = int(n)
    if ni <= 0:
        raise HoutPackError(f"{name}: invalid square dimension {ni}")
    expect = ni * (ni + 1) // 2
    if packed.ndim != 1 or packed.dtype != torch.float32 or int(packed.numel()) != expect:
        raise HoutPackError(
            f"{name}: expected 1-D float32 tensor of length {expect} for dim {ni}, "
            f"got {packed.dtype} {tuple(packed.shape)}"
        )
    src_u32 = packed.detach().cpu().contiguous().numpy().view(np.uint32)
    if src_u32.dtype.byteorder == ">" or (src_u32.dtype.byteorder == "=" and np.little_endian is False):
        src_u32 = np.ascontiguousarray(src_u32.astype("<u4"))
    h = hashlib.sha256()
    row_buf = np.empty((ni,), dtype="<u4")
    # For j <= i, the packed index of (j, i) is row_base[j] + i.
    rows = np.arange(ni, dtype=np.int64)
    row_base = rows * ni - rows * (rows + 1) // 2
    for i, base in enumerate(row_base):
        if i > 0:
            row_buf[:i] = src_u32[row_base[:i] + i]
        off = base + i
        row_buf[i:] = src_u32[off : off + (ni - i)]
        h.update(row_buf)
    return h.hexdigest()


def is_bitwise_symmetric_block_fp32(t: torch.Tensor, *, name: str = "tensor") -> bool:
    """True iff ``t`` is a finite ``[..., b, b]`` FP32 tensor bitwise-symmetric in its last two axes."""
    assert_finite_tensor(t, name)
    if t.ndim < 3 or t.dtype != torch.float32:
        return False
    b0, b1 = int(t.shape[-2]), int(t.shape[-1])
    if b0 <= 0 or b0 != b1:
        return False
    u32 = t.detach().cpu().contiguous().numpy().view(np.uint32)
    return bool(np.array_equal(u32, np.swapaxes(u32, -1, -2)))


def pack_fp32_block_triu_rowmajor(t: torch.Tensor, *, name: str = "tensor") -> torch.Tensor:
    """Pack ``[..., b, b]`` FP32 blocks into ``[..., b*(b+1)//2]`` by exact ``uint32`` bit copy."""
    assert_finite_tensor(t, name)
    if t.ndim < 3 or t.dtype != torch.float32 or int(t.shape[-2]) != int(t.shape[-1]) or int(t.shape[-1]) <= 0:
        raise HoutPackError(f"{name}: expected [..., b, b] FP32 block tensor, got {t.dtype} {tuple(t.shape)}")
    b = int(t.shape[-1])
    r, c = np.triu_indices(b)
    u32 = t.detach().cpu().contiguous().numpy().view(np.uint32)
    packed_u32 = np.ascontiguousarray(u32[..., r, c])
    return torch.from_numpy(packed_u32.view(np.float32))


def unpack_fp32_block_triu_rowmajor(
    packed: torch.Tensor,
    logical_shape: list[int] | tuple[int, ...],
    *,
    name: str = "tensor",
) -> torch.Tensor:
    """Reconstruct ``[..., b, b]`` FP32 block tensor from ``[..., b*(b+1)//2]`` by exact ``uint32`` bit copy."""
    assert_finite_tensor(packed, name)
    shape = [int(x) for x in logical_shape]
    if len(shape) < 3 or shape[-2] != shape[-1] or shape[-1] <= 0:
        raise HoutPackError(f"{name}: invalid block logical_shape {shape!r}")
    b = shape[-1]
    expect_shape = shape[:-2] + [b * (b + 1) // 2]
    if packed.dtype != torch.float32 or list(packed.shape) != expect_shape:
        raise HoutPackError(
            f"{name}: expected float32 {expect_shape} for logical_shape {shape}, got {packed.dtype} {list(packed.shape)}"
        )
    r, c = np.triu_indices(b)
    src_u32 = packed.detach().cpu().contiguous().numpy().view(np.uint32)
    out_u32 = np.empty(tuple(shape), dtype=np.uint32)
    out_u32[..., r, c] = src_u32
    out_u32[..., c, r] = src_u32
    return torch.from_numpy(out_u32.view(np.float32))


def pack_hout_tensor(
    t: torch.Tensor,
    *,
    name: str,
    already_triu_dim: int | None = None,
    already_block_shape: list[int] | None = None,
    is_expert_block: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Pack one ``H_out`` tensor losslessly with strict bitwise-symmetry and no-double-pack guarantees.

    - Finite square FP32 matrices pack to row-major inclusive upper triangle ONLY on exact ``uint32``
      off-diagonal symmetry (preserving signed-zero asymmetry raw!).
    - Asymmetric square, rectangular, and non-FP32 tensors remain raw/unpacked.
    - Already-packed tensors (``already_triu_dim`` or ``already_block_shape``) are verified and kept
      intact without ever halving twice.
    - Any non-finite value (``NaN`` / ``Inf``) raises ``HoutPackError``.
    """
    assert_finite_tensor(t, name)
    tc = t.detach().cpu().contiguous()
    dtype_s = _TORCH_DTYPE_NAMES.get(tc.dtype)
    if dtype_s is None:
        raise HoutPackError(f"{name}: unsupported tensor dtype {tc.dtype}")

    if already_triu_dim is not None:
        dim = int(already_triu_dim)
        if dim <= 0 or tc.ndim != 1 or int(tc.numel()) != dim * (dim + 1) // 2:
            raise HoutPackError(
                f"{name}: already-packed tensor shape {tuple(tc.shape)} does not match declared dim {dim}"
            )
        if tc.dtype == torch.float32:
            return tc, {
                "dtype": dtype_s,
                "encoding": ENCODING_FP32_TRIU_U32,
                "logical_shape": [dim, dim],
                "stored_shape": [int(tc.numel())],
                "stored_sha256": canonical_tensor_sha256(tc),
                "reconstructed_sha256": reconstructed_triu_sha256(tc, dim, name=name),
            }
        # Non-FP32 already-packed (e.g. FP64 fallback Gram): unpack once to canonical raw storage.
        from fitq.convert.hout_fast import unpack_sym_triu_fast

        full = unpack_sym_triu_fast(tc, dim).detach().cpu().contiguous()
        sha = canonical_tensor_sha256(full)
        return full, {
            "dtype": dtype_s,
            "encoding": ENCODING_RAW,
            "logical_shape": [dim, dim],
            "stored_shape": [dim, dim],
            "stored_sha256": sha,
            "reconstructed_sha256": sha,
        }

    if already_block_shape is not None:
        shape = [int(x) for x in already_block_shape]
        if len(shape) < 3 or shape[-2] != shape[-1] or shape[-1] <= 0:
            raise HoutPackError(f"{name}: invalid already-packed block shape {shape!r}")
        b = shape[-1]
        expect = shape[:-2] + [b * (b + 1) // 2]
        if tc.dtype != torch.float32 or list(tc.shape) != expect:
            raise HoutPackError(
                f"{name}: already-packed expert block {tc.dtype} {list(tc.shape)} does not match {expect}"
            )
        expanded = unpack_fp32_block_triu_rowmajor(tc, shape, name=name)
        return tc, {
            "dtype": dtype_s,
            "encoding": ENCODING_FP32_BLOCK_TRIU_U32,
            "logical_shape": shape,
            "stored_shape": list(tc.shape),
            "stored_sha256": canonical_tensor_sha256(tc),
            "reconstructed_sha256": canonical_tensor_sha256(expanded),
        }

    if is_expert_block and tc.ndim >= 3 and tc.dtype == torch.float32 and tc.shape[-2] == tc.shape[-1] and tc.shape[-1] > 0:
        orig_sha = canonical_tensor_sha256(tc)
        if is_bitwise_symmetric_block_fp32(tc, name=name):
            packed = pack_fp32_block_triu_rowmajor(tc, name=name)
            return packed, {
                "dtype": dtype_s,
                "encoding": ENCODING_FP32_BLOCK_TRIU_U32,
                "logical_shape": [int(x) for x in tc.shape],
                "stored_shape": [int(x) for x in packed.shape],
                "stored_sha256": canonical_tensor_sha256(packed),
                "reconstructed_sha256": orig_sha,
            }
        return tc, {
            "dtype": dtype_s,
            "encoding": ENCODING_RAW,
            "logical_shape": [int(x) for x in tc.shape],
            "stored_shape": [int(x) for x in tc.shape],
            "stored_sha256": orig_sha,
            "reconstructed_sha256": orig_sha,
        }

    if tc.ndim == 2 and tc.dtype == torch.float32 and tc.shape[0] == tc.shape[1] and tc.shape[0] > 0:
        orig_sha = canonical_tensor_sha256(tc)
        if is_bitwise_symmetric_fp32(tc, name=name):
            packed = pack_fp32_triu_rowmajor(tc, name=name)
            recon_sha = reconstructed_triu_sha256(packed, int(tc.shape[0]), name=name)
            if recon_sha != orig_sha:
                raise HoutPackError(f"{name}: upper-triangle round-trip SHA-256 mismatch")
            return packed, {
                "dtype": dtype_s,
                "encoding": ENCODING_FP32_TRIU_U32,
                "logical_shape": [int(tc.shape[0]), int(tc.shape[1])],
                "stored_shape": [int(packed.numel())],
                "stored_sha256": canonical_tensor_sha256(packed),
                "reconstructed_sha256": orig_sha,
            }
        return tc, {
            "dtype": dtype_s,
            "encoding": ENCODING_RAW,
            "logical_shape": [int(tc.shape[0]), int(tc.shape[1])],
            "stored_shape": [int(tc.shape[0]), int(tc.shape[1])],
            "stored_sha256": orig_sha,
            "reconstructed_sha256": orig_sha,
        }

    raw_sha = canonical_tensor_sha256(tc)
    return tc, {
        "dtype": dtype_s,
        "encoding": ENCODING_RAW,
        "logical_shape": [int(x) for x in tc.shape],
        "stored_shape": [int(x) for x in tc.shape],
        "stored_sha256": raw_sha,
        "reconstructed_sha256": raw_sha,
    }


def unpack_hout_tensor(
    stored: torch.Tensor,
    meta: dict[str, Any],
    *,
    name: str = "tensor",
    verify: bool = True,
) -> torch.Tensor:
    """Reconstruct one tensor from stored safetensors payload and verify SHA-256 digests."""
    assert_finite_tensor(stored, name)
    tc = stored.detach().cpu().contiguous()
    expect_dtype = str(meta.get("dtype") or "")
    got_dtype = _TORCH_DTYPE_NAMES.get(tc.dtype, str(tc.dtype))
    if expect_dtype and got_dtype != expect_dtype:
        raise HoutPackError(f"{name}: dtype mismatch (expected {expect_dtype!r}, got {got_dtype!r})")
    expect_stored_shape = meta.get("stored_shape")
    if isinstance(expect_stored_shape, list) and list(tc.shape) != [int(x) for x in expect_stored_shape]:
        raise HoutPackError(f"{name}: stored shape mismatch (expected {expect_stored_shape}, got {list(tc.shape)})")
    if verify and meta.get("stored_sha256"):
        got_stored = canonical_tensor_sha256(tc)
        if got_stored != str(meta["stored_sha256"]):
            raise HoutPackError(
                f"{name}: stored_sha256 mismatch (expected {str(meta['stored_sha256'])[:12]}..., got {got_stored[:12]}...)"
            )

    enc = str(meta.get("encoding") or ENCODING_RAW)
    if enc == ENCODING_RAW:
        out = tc
    elif enc == ENCODING_FP32_TRIU_U32:
        lshape = meta.get("logical_shape")
        if not (isinstance(lshape, list) and len(lshape) == 2 and int(lshape[0]) == int(lshape[1])):
            raise HoutPackError(f"{name}: invalid logical_shape {lshape!r} for {enc}")
        out = unpack_fp32_triu_rowmajor(tc, int(lshape[0]), name=name)
    elif enc == ENCODING_FP32_BLOCK_TRIU_U32:
        lshape = meta.get("logical_shape")
        if not (isinstance(lshape, list) and len(lshape) >= 3):
            raise HoutPackError(f"{name}: invalid logical_shape {lshape!r} for {enc}")
        out = unpack_fp32_block_triu_rowmajor(tc, lshape, name=name)
    else:
        raise HoutPackError(f"{name}: unsupported encoding {enc!r}")

    if verify and meta.get("reconstructed_sha256"):
        got_recon = canonical_tensor_sha256(out)
        if got_recon != str(meta["reconstructed_sha256"]):
            raise HoutPackError(
                f"{name}: reconstructed_sha256 mismatch "
                f"(expected {str(meta['reconstructed_sha256'])[:12]}..., got {got_recon[:12]}...)"
            )
    return out


_SAFETENSORS_FALLBACK_ERRNOS = frozenset({errno.ENOMEM, errno.ENODEV, errno.EINVAL})
_SAFETENSORS_FALLBACK_MSG_TOKENS = (
    "cannot allocate memory",
    "out of memory",
    "outofmemory",
    "no such device",
    "invalid argument",
    "mmap",
    f"os error {errno.ENOMEM}",
    f"os error {errno.ENODEV}",
    f"os error {errno.EINVAL}",
)
_SAFETENSORS_MAX_HEADER_BYTES = 100_000_000

_TORCH_TO_ST_DTYPE: dict[torch.dtype, str] = {
    torch.float32: "F32",
    torch.float64: "F64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}
for _attr, _code in (("uint16", "U16"), ("uint32", "U32"), ("uint64", "U64")):
    _dt = getattr(torch, _attr, None)
    if _dt is not None:
        _TORCH_TO_ST_DTYPE[_dt] = _code

_ST_DTYPE_TO_TORCH: dict[str, torch.dtype] = {v: k for k, v in _TORCH_TO_ST_DTYPE.items()}


def _is_chunked_safetensors_fallback_error(exc: BaseException) -> bool:
    """True only for constrained-FS / mmap failures (ENOMEM/ENODEV/EINVAL or matching SafetensorError)."""
    if isinstance(exc, OSError):
        return exc.errno in _SAFETENSORS_FALLBACK_ERRNOS
    try:
        from safetensors import SafetensorError
    except Exception:
        return False
    if isinstance(exc, SafetensorError):
        msg = str(exc).lower()
        return any(tok in msg for tok in _SAFETENSORS_FALLBACK_MSG_TOKENS)
    return False


def _write_safetensors_chunked(
    tensors: dict[str, torch.Tensor],
    dst_tmp: Path,
    *,
    metadata: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Stream safetensors to ``dst_tmp`` in <=256 KiB chunks without materializing a full-shard bytes buffer."""
    from fitq.format.header import write_bytes_chunked, write_chunks_chunked

    if sys.byteorder != "little" or any(t.dtype not in _TORCH_TO_ST_DTYPE for t in tensors.values()):
        from safetensors.torch import save as st_save

        blob = st_save(tensors, metadata=metadata)
        try:
            digest = hashlib.sha256(blob).hexdigest()
            size = len(blob)
            write_bytes_chunked(dst_tmp, blob)
            return size, digest
        finally:
            del blob

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    keep_refs: list[Any] = []
    chunks: list[Any] = []
    offset = 0
    for name in sorted(tensors.keys()):
        tc = tensors[name].detach().cpu().contiguous()
        raw_u8 = _tensor_to_le_uint8_view(tc)
        nbytes = int(raw_u8.size)
        header[name] = {
            "dtype": _TORCH_TO_ST_DTYPE[tc.dtype],
            "shape": [int(s) for s in tc.shape],
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
        if nbytes > 0:
            keep_refs.append((tc, raw_u8))
            chunks.append(memoryview(raw_u8))

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    len_prefix = struct.pack("<Q", len(hdr_bytes))
    return write_chunks_chunked(dst_tmp, [len_prefix, hdr_bytes, *chunks])


class _DictSafeOpen:
    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self._tensors = tensors

    def __enter__(self) -> "_DictSafeOpen":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def keys(self):
        return self._tensors.keys()

    def get_tensor(self, k: str) -> torch.Tensor:
        return self._tensors[k]


class _ChunkedSafeOpen:
    """Lazy per-tensor safetensors reader using <=256 KiB chunked reads with ENOMEM retry (no mmap, no full-file RAM copy)."""

    def __init__(self, path_p: Path) -> None:
        from fitq.convert.runtime.subprocess_orch import _ChunkedFileReader

        self._path = Path(path_p)
        self._fh = open(self._path, "rb")
        try:
            self._reader = _ChunkedFileReader(self._fh)
            file_size = int(os.fstat(self._fh.fileno()).st_size)
            hdr_len_raw = self._reader.read(8)
            if len(hdr_len_raw) != 8:
                raise HoutPackError(f"{self._path}: truncated safetensors header length")
            hlen = int(struct.unpack("<Q", hdr_len_raw)[0])
            if hlen <= 0 or hlen > _SAFETENSORS_MAX_HEADER_BYTES or (8 + hlen) > file_size:
                raise HoutPackError(f"{self._path}: invalid safetensors header length {hlen}")
            hdr_raw = self._reader.read(hlen)
            if len(hdr_raw) != hlen:
                raise HoutPackError(f"{self._path}: truncated safetensors header")
            try:
                hdr = json.loads(hdr_raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise HoutPackError(f"{self._path}: malformed safetensors JSON header ({exc})") from None
            if not isinstance(hdr, dict):
                raise HoutPackError(f"{self._path}: safetensors header must be a JSON object")
            self._data_offset = 8 + hlen
            data_bytes = file_size - self._data_offset
            entries: dict[str, tuple[torch.dtype, list[int], int, int]] = {}
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                if not isinstance(v, dict):
                    raise HoutPackError(f"{self._path}:{k}: malformed safetensors entry")
                st_dt = v.get("dtype")
                if st_dt not in _ST_DTYPE_TO_TORCH:
                    raise KeyError(f"unsupported dtype {st_dt!r}")
                tdt = _ST_DTYPE_TO_TORCH[st_dt]
                shape = v.get("shape")
                offsets = v.get("data_offsets")
                if (
                    not isinstance(shape, list)
                    or not all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in shape)
                    or not isinstance(offsets, list)
                    or len(offsets) != 2
                    or not all(isinstance(o, int) and not isinstance(o, bool) for o in offsets)
                ):
                    raise HoutPackError(f"{self._path}:{k}: malformed shape/offsets")
                start, end = int(offsets[0]), int(offsets[1])
                expect_bytes = math.prod(shape) * int(torch.empty((), dtype=tdt).element_size())
                if start < 0 or end < start or end > data_bytes or (end - start) != expect_bytes:
                    raise HoutPackError(f"{self._path}:{k}: invalid safetensors data_offsets {[start, end]}")
                entries[k] = (tdt, [int(s) for s in shape], start, end)
            self._entries = entries
        except BaseException:
            self._fh.close()
            raise

    def __enter__(self) -> "_ChunkedSafeOpen":
        return self

    def __exit__(self, *exc: Any) -> bool:
        self._fh.close()
        return False

    def keys(self):
        return self._entries.keys()

    def get_tensor(self, k: str) -> torch.Tensor:
        tdt, shape, start, end = self._entries[k]
        t = torch.empty(shape, dtype=tdt, device="cpu")
        nbytes = end - start
        if nbytes > 0:
            self._reader.seek(self._data_offset + start)
            buf_mv = memoryview(t.reshape(-1).view(torch.uint8).numpy())
            got = self._reader.readinto(buf_mv)
            if got != nbytes:
                raise HoutPackError(f"{self._path}:{k}: truncated tensor payload ({got} != {nbytes})")
        return t


def _open_safetensors(path_p: Path):
    """Open a safetensors shard via streaming ``safe_open``, falling back to chunked reads only on mmap/OS failures."""
    from safetensors import safe_open

    try:
        return safe_open(str(path_p), framework="pt", device="cpu")
    except Exception as exc:
        if not _is_chunked_safetensors_fallback_error(exc):
            raise
        if sys.byteorder == "little":
            try:
                return _ChunkedSafeOpen(path_p)
            except KeyError:
                pass
        from safetensors.torch import load as st_load
        from fitq.format.header import read_bytes_chunked

        raw = read_bytes_chunked(path_p)
        blob = bytes(raw)
        del raw
        tensors = st_load(blob)
        del blob
        return _DictSafeOpen(tensors)


def _atomic_save_safetensors(tensors: dict[str, torch.Tensor], dst: Path, *, metadata: dict[str, str] | None = None) -> tuple[int, str]:
    from safetensors.torch import save_file

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    try:
        try:
            save_file(tensors, str(tmp), metadata=metadata)
        except Exception as exc:
            if not _is_chunked_safetensors_fallback_error(exc):
                raise
            tmp.unlink(missing_ok=True)
            size, digest = _write_safetensors_chunked(tensors, tmp, metadata=metadata)
            os.replace(tmp, dst)
            return size, digest
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return int(dst.stat().st_size), file_sha256(dst)


def _out_shard_name(legacy_name: str) -> tuple[str, int | None]:
    m = _LAYER_PT_RE.match(legacy_name)
    if m:
        li = int(m.group(1))
        return f"layer-{li:03d}.safetensors", li
    ms = _LAYER_ST_RE.match(legacy_name)
    if ms:
        li = int(ms.group(1))
        return f"layer-{li:03d}.safetensors", li
    if legacy_name in ("mtp.pt", "mtp.safetensors"):
        return "mtp.safetensors", None
    stem = legacy_name.removesuffix(".pt").removesuffix(".safetensors")
    return f"{stem}.safetensors", None


def export_hout_to_safetensors(
    src_hout_dir: Path | str,
    dst_hout_dir: Path | str,
    *,
    recipe_id: str | None = None,
    model_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export an ``H_out`` directory (``.pt`` or already-packed safetensors) into lossless safetensors shards.

    Already-packed tensors (``dense_triu``, ``block_triu_v1``, or an existing ``fitq-hout-safetensors/1``
    directory) are verified and preserved verbatim without ever double-halving.
    """
    src = Path(src_hout_dir)
    dst = Path(dst_hout_dir)
    mp = src / "manifest.json"
    if not mp.is_file():
        raise HoutPackError(f"{src}: missing manifest.json")
    try:
        src_man = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HoutPackError(f"{mp}: unreadable manifest ({exc})") from None
    if not isinstance(src_man, dict):
        raise HoutPackError(f"{mp}: manifest must be a JSON object")

    src_is_st = src_man.get("format") == HOUT_SAFETENSORS_FORMAT
    src_files = src_man.get("files")
    if not isinstance(src_files, dict) or not src_files:
        raise HoutPackError(f"{mp}: manifest declares no H_out files")

    dst.mkdir(parents=True, exist_ok=True)
    out_files: dict[str, dict[str, Any]] = {}
    packed_count = 0
    raw_count = 0

    for fname in sorted(src_files.keys()):
        src_fp = src / fname
        if not src_fp.is_file():
            raise HoutPackError(f"{src_fp}: H_out shard listed in manifest is missing")
        out_name, layer_idx = _out_shard_name(fname)
        tensors_out: dict[str, torch.Tensor] = {}
        tensors_meta: dict[str, dict[str, Any]] = {}
        has_experts = False
        ntok_val: int | None = None

        if src_is_st:
            fmeta = src_files[fname]
            if not isinstance(fmeta, dict):
                raise HoutPackError(f"{mp}: malformed file metadata for {fname}")
            if fmeta.get("sha256") and file_sha256(src_fp) != str(fmeta["sha256"]):
                raise HoutPackError(f"{src_fp}: shard SHA-256 mismatch against manifest")
            src_tmeta = fmeta.get("tensors") or {}
            has_experts = bool(fmeta.get("has_experts", False))
            if fmeta.get("ntok") is not None:
                ntok_val = int(fmeta["ntok"])
            with _open_safetensors(src_fp) as sf:
                if set(sf.keys()) != set(src_tmeta.keys()):
                    raise HoutPackError(f"{src_fp}: tensor key set differs from manifest")
                for tk in sorted(src_tmeta.keys()):
                    tm = src_tmeta[tk]
                    enc = str(tm.get("encoding") or ENCODING_RAW)
                    t_val = sf.get_tensor(tk)
                    if enc == ENCODING_FP32_TRIU_U32:
                        packed_t, pmeta = pack_hout_tensor(
                            t_val, name=tk, already_triu_dim=int(tm["logical_shape"][0]),
                        )
                    elif enc == ENCODING_FP32_BLOCK_TRIU_U32:
                        packed_t, pmeta = pack_hout_tensor(
                            t_val, name=tk, already_block_shape=list(tm["logical_shape"]),
                        )
                    else:
                        is_eb = (tm.get("kind") == "experts" and tm.get("name") in EXPERT_BLOCK_KEYS)
                        packed_t, pmeta = pack_hout_tensor(t_val, name=tk, is_expert_block=is_eb)
                    del t_val
                    if tm.get("reconstructed_sha256") and pmeta["reconstructed_sha256"] != str(tm["reconstructed_sha256"]):
                        raise HoutPackError(f"{src_fp}:{tk}: reconstructed_sha256 mismatch during re-export")
                    tensors_out[tk] = packed_t
                    tensors_meta[tk] = {
                        "kind": tm.get("kind", "dense"),
                        "name": tm.get("name", tk),
                        **pmeta,
                    }
                    if pmeta["encoding"] != ENCODING_RAW:
                        packed_count += 1
                    else:
                        raw_count += 1
        else:
            want_sha = src_files[fname]
            if isinstance(want_sha, str) and file_sha256(src_fp) != want_sha:
                raise HoutPackError(f"{src_fp}: sha256 differs from manifest")
            try:
                from fitq.convert.runtime.subprocess_orch import _ChunkedFileReader

                with open(src_fp, "rb") as fh:
                    rec = torch.load(_ChunkedFileReader(fh), map_location="cpu", weights_only=True)
            except Exception as exc:
                raise HoutPackError(
                    f"{src_fp}: failed safe weights_only=True load of legacy H_out shard ({exc})"
                ) from None
            if not isinstance(rec, dict) or not isinstance(rec.get("dense"), dict):
                raise HoutPackError(f"{src_fp}: invalid H_out record (missing 'dense' dict)")
            triu_dims = rec.get(HOUT_DENSE_TRIU_KEY) or {}
            if not isinstance(triu_dims, dict):
                raise HoutPackError(f"{src_fp}: invalid {HOUT_DENSE_TRIU_KEY} metadata")
            for lin_name in sorted(rec["dense"].keys()):
                t_val = rec["dense"][lin_name]
                if not isinstance(t_val, torch.Tensor):
                    raise HoutPackError(f"{src_fp}: dense[{lin_name!r}] is not a Tensor")
                tk = f"dense.{lin_name}"
                already_dim = int(triu_dims[lin_name]) if lin_name in triu_dims else None
                packed_t, pmeta = pack_hout_tensor(t_val, name=tk, already_triu_dim=already_dim)
                tensors_out[tk] = packed_t
                tensors_meta[tk] = {"kind": "dense", "name": lin_name, **pmeta}
                if pmeta["encoding"] != ENCODING_RAW:
                    packed_count += 1
                else:
                    raw_count += 1
            ex_rec = rec.get("experts")
            if isinstance(ex_rec, dict) and ex_rec:
                has_experts = True
                blk_shapes = ex_rec.get(EXPERT_BLOCK_LAYOUT) or {}
                if not isinstance(blk_shapes, dict):
                    raise HoutPackError(f"{src_fp}: invalid experts {EXPERT_BLOCK_LAYOUT} metadata")
                for ek in sorted(ex_rec.keys()):
                    if ek == EXPERT_BLOCK_LAYOUT:
                        continue
                    ev = ex_rec[ek]
                    if ek == "ntok":
                        ntok_val = int(ev)
                        t_ntok = torch.tensor(ntok_val, dtype=torch.int64)
                        packed_t, pmeta = pack_hout_tensor(t_ntok, name="experts.ntok")
                        tensors_out["experts.ntok"] = packed_t
                        tensors_meta["experts.ntok"] = {"kind": "experts", "name": "ntok", **pmeta}
                        raw_count += 1
                        continue
                    if not isinstance(ev, torch.Tensor):
                        raise HoutPackError(f"{src_fp}: experts[{ek!r}] is not a Tensor")
                    tk = f"experts.{ek}"
                    already_bs = list(blk_shapes[ek]) if ek in blk_shapes else None
                    packed_t, pmeta = pack_hout_tensor(
                        ev,
                        name=tk,
                        already_block_shape=already_bs,
                        is_expert_block=(ek in EXPERT_BLOCK_KEYS),
                    )
                    tensors_out[tk] = packed_t
                    tensors_meta[tk] = {"kind": "experts", "name": ek, **pmeta}
                    if pmeta["encoding"] != ENCODING_RAW:
                        packed_count += 1
                    else:
                        raw_count += 1

        st_meta = {
            "format": HOUT_SAFETENSORS_FORMAT,
            **({"recipe_id": str(recipe_id)} if recipe_id else {}),
            **({"layer": str(layer_idx)} if layer_idx is not None else {"role": "mtp"}),
        }
        n_bytes, shard_sha = _atomic_save_safetensors(tensors_out, dst / out_name, metadata=st_meta)
        out_files[out_name] = {
            "layer": layer_idx,
            "legacy_name": (f"layer{layer_idx:03d}.pt" if layer_idx is not None else ("mtp.pt" if out_name == "mtp.safetensors" else fname)),
            "bytes": n_bytes,
            "sha256": shard_sha,
            "has_experts": has_experts,
            **({"ntok": ntok_val} if ntok_val is not None else {}),
            "tensors": tensors_meta,
        }

    out_man: dict[str, Any] = {
        "format": HOUT_SAFETENSORS_FORMAT,
        **({"recipe_id": str(recipe_id)} if recipe_id else {}),
    }
    for mk in _MANIFEST_MIRROR_KEYS:
        if mk in src_man and src_man[mk] is not None:
            out_man[mk] = pathfree(src_man[mk])
    if model_identity is not None and not isinstance(out_man.get("model"), dict):
        out_man["model"] = pathfree(model_identity)
    out_man["packing"] = {
        "packed_tensors": packed_count,
        "raw_tensors": raw_count,
        "symmetric_encoding": ENCODING_FP32_TRIU_U32,
        "block_encoding": ENCODING_FP32_BLOCK_TRIU_U32,
    }
    out_man["files"] = out_files
    man_path = dst / "manifest.json"
    atomic_write_json(man_path, out_man, indent=2, sort_keys=True, trailing_newline=True)
    return {
        "dir": str(dst),
        "manifest_path": str(man_path),
        "manifest_sha256": file_sha256(man_path),
        "manifest": out_man,
    }


def load_hout_safetensors_layer(
    shard_path: Path | str,
    file_meta: dict[str, Any],
    *,
    unpack: bool = True,
    unpack_experts: bool | None = None,
    dense_subset: set[str] | None = None,
    verify: bool = True,
    verify_file_sha: bool = True,
) -> dict[str, Any]:
    """Load and verify one ``fitq-hout-safetensors/1`` shard into ``HoutSource`` record layout.

    Uses ``safetensors.safe_open`` so single-pass unpacking never holds both full packed and
    unpacked shards in RAM simultaneously, and ``dense_subset`` reads ONLY requested dense keys
    from disk.

    When ``unpack=True``, returns ``{"dense": {name: Tensor}, "experts": dict | None}`` with every
    requested tensor reconstructed by exact bit-pattern copy and verified against ``reconstructed_sha256``.
    When ``unpack=False``, returns raw packed dense tensors plus ``dense_triu`` metadata (verifying
    ``stored_sha256``), while ``unpack_experts`` independently controls whether expert block tensors
    are unpacked (defaulting to ``unpack``).
    """
    fp = Path(shard_path)
    if not fp.is_file():
        raise HoutPackError(f"{fp}: H_out shard file missing")
    if verify and verify_file_sha and file_meta.get("sha256"):
        got_fsha = file_sha256(fp)
        if got_fsha != str(file_meta["sha256"]):
            raise HoutPackError(f"{fp}: sha256 differs from manifest")
    tmeta_all = file_meta.get("tensors")
    if not isinstance(tmeta_all, dict):
        raise HoutPackError(f"{fp}: manifest missing tensor descriptors")

    eff_unpack_experts = bool(unpack) if unpack_experts is None else bool(unpack_experts)
    dense_out: dict[str, torch.Tensor] = {}
    dense_triu: dict[str, int] = {}
    experts_out: dict[str, Any] = {}
    expert_blocks: dict[str, list[int]] = {}
    has_experts = bool(file_meta.get("has_experts", False))

    with _open_safetensors(fp) as sf:
        file_keys = set(sf.keys())
        if file_keys != set(tmeta_all.keys()):
            raise HoutPackError(
                f"{fp}: tensor keys mismatch (expected {sorted(tmeta_all.keys())[:4]}, got {sorted(file_keys)[:4]})"
            )

        for tk in sorted(tmeta_all.keys()):
            tm = tmeta_all[tk]
            kind = str(tm.get("kind") or "")
            name = str(tm.get("name") or tk)
            enc = str(tm.get("encoding") or ENCODING_RAW)
            if kind == "dense":
                if dense_subset is not None and name not in dense_subset:
                    continue
                raw_t = sf.get_tensor(tk)
                if unpack:
                    dense_out[name] = unpack_hout_tensor(raw_t, tm, name=tk, verify=verify)
                else:
                    tc = raw_t.detach().cpu().contiguous()
                    assert_finite_tensor(tc, tk)
                    if verify and tm.get("stored_sha256") and canonical_tensor_sha256(tc) != str(tm["stored_sha256"]):
                        raise HoutPackError(f"{fp}:{tk}: stored_sha256 mismatch")
                    dense_out[name] = tc
                    if enc == ENCODING_FP32_TRIU_U32:
                        dense_triu[name] = int(tm["logical_shape"][0])
                del raw_t
            elif kind == "experts":
                if dense_subset is not None:
                    continue
                has_experts = True
                raw_t = sf.get_tensor(tk)
                if name == "ntok":
                    t_ntok = unpack_hout_tensor(raw_t, tm, name=tk, verify=verify)
                    experts_out["ntok"] = int(t_ntok.item())
                    del raw_t
                    continue
                if eff_unpack_experts:
                    experts_out[name] = unpack_hout_tensor(raw_t, tm, name=tk, verify=verify)
                else:
                    tc = raw_t.detach().cpu().contiguous()
                    assert_finite_tensor(tc, tk)
                    if verify and tm.get("stored_sha256") and canonical_tensor_sha256(tc) != str(tm["stored_sha256"]):
                        raise HoutPackError(f"{fp}:{tk}: stored_sha256 mismatch")
                    experts_out[name] = tc
                    if enc == ENCODING_FP32_BLOCK_TRIU_U32:
                        expert_blocks[name] = [int(x) for x in tm["logical_shape"]]
                del raw_t

    if has_experts and "ntok" not in experts_out and file_meta.get("ntok") is not None and dense_subset is None:
        experts_out["ntok"] = int(file_meta["ntok"])
    if expert_blocks and experts_out:
        experts_out[EXPERT_BLOCK_LAYOUT] = expert_blocks

    out: dict[str, Any] = {
        "dense": dense_out,
        "experts": (experts_out if (has_experts and dense_subset is None) else None),
    }
    if dense_triu and not unpack:
        out[HOUT_DENSE_TRIU_KEY] = dense_triu
    return out
