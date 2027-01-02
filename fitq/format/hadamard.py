# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Random Hadamard transform (RHT) used for incoherence processing (QuIP#/EXL3 style).

For a dimension n we use the orthogonal matrix
    U = blockdiag(Had_b, ..., Had_b) @ diag(s),   s in {-1,+1}^n,  Had_b = Sylvester Hadamard / sqrt(b)
with b a power of two dividing n (default: the largest power of two dividing n, optionally capped).
Applied to a weight W [m, n] (rows = outputs) and its input Hessian H [n, n]:
    W~ = V W U^T,   H~ = U H U^T,   so   W~ (U x) = V (W x)
and the quantised weight is folded back:  W^ = V^T Q~ U  (exactly equivalent model, no online ops needed
for weight-only evaluation).

Includes `RHT.from_signs` so the file reader reconstructs rotations directly from stored sign bits.
"""
from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

_HCACHE: dict = {}
_HPM1_CACHE: dict = {}


def _hadamard_pm1(b: int, device, dtype) -> torch.Tensor:
    """Unnormalized +/-1 Sylvester Hadamard matrix of size b (power of two)."""
    import torch
    assert b > 0 and b & (b - 1) == 0, f"Hadamard block must be a power of two, got {b}"
    key = (b, str(device), dtype)
    if key not in _HPM1_CACHE:
        h = torch.ones(1, 1, dtype=torch.float64)
        while h.shape[0] < b:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HPM1_CACHE[key] = h.to(device=device, dtype=dtype)
    return _HPM1_CACHE[key]


def hadamard_matrix(b: int, device, dtype=None) -> torch.Tensor:
    """Normalised Sylvester Hadamard matrix of size b (power of two). Symmetric and orthogonal."""
    import torch
    if dtype is None:
        dtype = torch.float32
    assert b > 0 and b & (b - 1) == 0, f"Hadamard block must be a power of two, got {b}"
    key = (b, str(device), dtype)
    if key not in _HCACHE:
        h = torch.ones(1, 1, dtype=torch.float64)
        while h.shape[0] < b:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HCACHE[key] = (h / math.sqrt(b)).to(device=device, dtype=dtype)
    return _HCACHE[key]


UNIVERSAL_TP_COL_SHARDED_SUFFIXES = (
    ".o_proj", ".down_proj", ".out_proj", ".down", ".shared_down_proj",
)
UNIVERSAL_TP_ROW_SHARDED_SUFFIXES = (
    ".q_proj", ".k_proj", ".v_proj", ".qkv_proj",
    ".q_b_proj", ".kv_b_proj",
    ".gate_proj", ".up_proj", ".gate_up_proj",
    ".in_proj_qkv", ".in_proj_z",
    ".wq", ".wk", ".wv",
    ".gate", ".up", ".gate_up",
    ".lm_head",
)
FUSED_GATE_UP_SUFFIXES = (".gate_up_proj", ".gate_up")


def is_fused_gate_up_name(name: str) -> bool:
    """True when a tensor or module name identifies a fused ``[gate; up]`` row-sharded projection."""
    stem = name[:-len(".weight")] if name.endswith(".weight") else name
    return stem.endswith(FUSED_GATE_UP_SUFFIXES)


def _load_registered_tp_sharding() -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Aggregate declarative ``tp_sharding`` suffixes from ``fitq/format/models/*.json``."""
    import json
    from pathlib import Path

    col = list(UNIVERSAL_TP_COL_SHARDED_SUFFIXES)
    row = list(UNIVERSAL_TP_ROW_SHARDED_SUFFIXES)
    strips: list[str] = []
    models_dir = Path(__file__).resolve().parent / "models"
    if models_dir.is_dir():
        for jp in sorted(models_dir.glob("*.json")):
            try:
                tp = json.loads(jp.read_text(encoding="utf-8")).get("tp_sharding") or {}
            except (OSError, ValueError):
                continue
            for s in tp.get("col_sharded") or ():
                if isinstance(s, str) and s and s not in col:
                    col.append(s)
            for s in tp.get("row_sharded") or ():
                if isinstance(s, str) and s and s not in row:
                    row.append(s)
            ss = tp.get("strip_suffix")
            if isinstance(ss, str) and ss and ss not in strips:
                strips.append(ss)
    return tuple(col), tuple(row), tuple(strips)


TP_COL_SHARDED_SUFFIXES, TP_ROW_SHARDED_SUFFIXES, _REGISTERED_STRIP_SUFFIXES = _load_registered_tp_sharding()
DEFAULT_TP_CANDIDATES = (1, 2, 3, 4, 6, 8, 12, 16)
DEFAULT_SHARDED_ROT_IN_MAX = 128
DEFAULT_ROT_IN_MAX_20 = 128


def validate_tp_safe(tp_div: int) -> int:
    """Validate --tp-safe N: accepts any positive integer N >= 1."""
    if isinstance(tp_div, bool) or not isinstance(tp_div, int) or tp_div < 1:
        raise ValueError(f"tp_div must be a positive integer >= 1, got {tp_div!r}")
    return int(tp_div)


def validate_rot_in_max(max_block: int | None) -> int | None:
    """Validate --rot-in-max: ``None`` or ``0`` = uncapped; otherwise a positive power of two."""
    if max_block is None:
        return None
    if isinstance(max_block, bool) or not isinstance(max_block, int):
        raise ValueError(f"rot_in_max must be None, 0, or a positive power of two, got {max_block!r}")
    if max_block == 0:
        return None
    if max_block < 1 or (max_block & (max_block - 1)) != 0:
        raise ValueError(f"rot_in_max must be 0 or a positive power of two, got {max_block!r}")
    return int(max_block)


def resolve_rot_in_max(
    rot_in_max: int | None,
    *,
    fitq_fmt: str = "1.0",
    single_node: bool = False,
    explicit: bool = False,
) -> int | None:
    """Resolve effective ``rot_in_max`` for a conversion run.

    - FITQ ``1.0`` (and legacy formats): unchanged (``0`` -> ``None`` uncapped, else ``rot_in_max``).
    - FITQ ``2.0-dev``: defaults to ``all-128x128`` (``rot_in_max <= 128``) for all rotated matrices,
      preserving smaller power-of-2 divisors/1 for edge shapes; explicit ``--rot-in-max`` (``0`` = uncapped,
      or an explicit power-of-2 cap) and ``--single-node`` opt-in restore wide rotation.
    """
    val = validate_rot_in_max(rot_in_max)
    if fitq_fmt not in ("2.0", "2.0-dev") or explicit or single_node:
        return val
    return DEFAULT_ROT_IN_MAX_20 if val is None else min(val, DEFAULT_ROT_IN_MAX_20)


def validate_rot_in_sharded_max(max_block: int | None) -> int | None:
    """Validate --rot-in-sharded-max: ``None`` or ``0`` disables the cap; otherwise a power of two >= 16."""
    if max_block is None:
        return None
    if isinstance(max_block, bool) or not isinstance(max_block, int):
        raise ValueError(f"rot_in_sharded_max must be None, 0, or a power of two >= 16, got {max_block!r}")
    if max_block == 0:
        return None
    if max_block < 16 or (max_block & (max_block - 1)) != 0:
        raise ValueError(f"rot_in_sharded_max must be 0 or a power of two >= 16, got {max_block!r}")
    return int(max_block)


def sharded_rot_in_cap(max_block_in: int | None, max_block_in_sharded: int | None) -> int | None:
    """Effective input-rotation cap for column-sharded (row-parallel) projections."""
    s_cap = validate_rot_in_sharded_max(max_block_in_sharded)
    caps = [int(c) for c in (max_block_in, s_cap) if c is not None]
    return min(caps) if caps else None


def pow2_block(n: int, max_block: int | None = None) -> int:
    b = n & (-n)
    if max_block:
        b = min(b, max_block)
    return b


def _strip_wrapper_suffix(key: str, tp_spec=None) -> str:
    """Strip model-declared wrapper submodule suffix (e.g. ``.linear``) before TP suffix checks."""
    if tp_spec is not None:
        ss = getattr(tp_spec, "strip_suffix", None) if not isinstance(tp_spec, dict) else tp_spec.get("strip_suffix")
        return key[: -len(ss)] if (ss and key.endswith(ss)) else key
    for ss in _REGISTERED_STRIP_SUFFIXES:
        if key.endswith(ss):
            return key[: -len(ss)]
    return key


def is_tp_col_sharded(key: str, tp_spec=None) -> bool:
    """True when an input rotation key belongs to a column-sharded (row-parallel) projection."""
    if ".in." not in key:
        return False
    stripped = _strip_wrapper_suffix(key, tp_spec=tp_spec)
    if tp_spec is not None:
        repl = getattr(tp_spec, "replicated", ()) if not isinstance(tp_spec, dict) else (tp_spec.get("replicated") or ())
        if repl and stripped.endswith(tuple(f".{r.lstrip('.')}" for r in repl if isinstance(r, str) and r)):
            return False
        extra = getattr(tp_spec, "col_sharded", ()) if not isinstance(tp_spec, dict) else (tp_spec.get("col_sharded") or ())
        return stripped.endswith(UNIVERSAL_TP_COL_SHARDED_SUFFIXES + tuple(extra))
    return stripped.endswith(TP_COL_SHARDED_SUFFIXES)


def is_tp_row_sharded(key: str, tp_spec=None) -> bool:
    """True when an output rotation key belongs to a row-sharded (column-parallel) projection."""
    if ".out." not in key:
        return False
    stripped = _strip_wrapper_suffix(key, tp_spec=tp_spec)
    # Single-head indexer key projection is replicated across TP ranks, not a multi-head K projection.
    if stripped.endswith(".indexer.wk"):
        return False
    if tp_spec is not None:
        repl = getattr(tp_spec, "replicated", ()) if not isinstance(tp_spec, dict) else (tp_spec.get("replicated") or ())
        if repl and stripped.endswith(tuple(f".{r.lstrip('.')}" for r in repl if isinstance(r, str) and r)):
            return False
        extra = getattr(tp_spec, "row_sharded", ()) if not isinstance(tp_spec, dict) else (tp_spec.get("row_sharded") or ())
        return stripped.endswith(UNIVERSAL_TP_ROW_SHARDED_SUFFIXES + tuple(extra))
    return stripped.endswith(TP_ROW_SHARDED_SUFFIXES)


def tp_safe_block(n: int, tp_div: int = 1, max_block: int | None = None, min_block: int = 16) -> int:
    """Largest power-of-two Hadamard block dividing ``n`` without crossing TP shard boundaries (``n // tp_div``),
    for ANY positive integer ``tp_div >= 1``. Never exceeds ``pow2_block(n // tp_div, max_block)``."""
    tp_div = validate_tp_safe(tp_div)
    if min_block < 1 or (min_block & (min_block - 1)) != 0:
        raise ValueError(f"min_block must be a positive power of two, got {min_block!r}")
    b_full = pow2_block(n, max_block)
    if tp_div == 1 or (n % tp_div) != 0:
        return b_full
    return pow2_block(n // tp_div, max_block)


def native_tp_compatibility(
    col_sharded: list[tuple[int, int]],
    candidates: tuple[int, ...] = DEFAULT_TP_CANDIDATES,
    *,
    row_sharded: list[tuple[int, int]] | None = None,
    fused_gate_up: list[tuple[int, int]] | None = None,
    a8_block_size: int | None = None,
) -> list[int]:
    """Return TP degrees in ``candidates`` supported natively without cross-shard Hadamard or A8 mixing.

    - ``col_sharded``: ``(K, rot_in)`` for column-sharded (row-parallel) projections. Each physical slice
      ``K // N`` must divide cleanly by ``rot_in`` and (when ``a8_block_size`` is set) by ``a8_block_size``.
    - ``row_sharded``: ``(M, rot_out)`` for single-output row-sharded (column-parallel) projections. Each
      physical slice ``M // N`` must divide cleanly by ``rot_out``.
    - ``fused_gate_up``: ``(M_2I, rot_out)`` for fused ``[gate; up]`` row-sharded projections. Both ``gate``
      and ``up`` halves (each ``M_2I // 2`` rows) are checked individually: ``M_2I % 2 == 0``,
      ``(M_2I // 2) % N == 0``, and ``((M_2I // 2) // N) % rot_out == 0``.
    """
    if a8_block_size is not None:
        if isinstance(a8_block_size, bool) or not isinstance(a8_block_size, int) or a8_block_size < 1:
            raise ValueError(f"a8_block_size must be None or a positive integer, got {a8_block_size!r}")
    cols = list(col_sharded)
    rows = list(row_sharded) if row_sharded else []
    fused = list(fused_gate_up) if fused_gate_up else []
    if not cols and not rows and not fused:
        return [1]
    a8_req = int(a8_block_size) if a8_block_size is not None else 1
    ok: list[int] = []
    for n in candidates:
        if n == 1:
            ok.append(1)
            continue
        col_ok = all(
            (dim % n == 0)
            and ((dim // n) % max(1, r) == 0)
            and ((dim // n) % a8_req == 0)
            for dim, r in cols
        )
        row_ok = all((dim % n == 0) and ((dim // n) % max(1, r) == 0) for dim, r in rows)
        fused_ok = all(
            (dim % 2 == 0)
            and ((dim // 2) % n == 0)
            and (((dim // 2) // n) % max(1, r) == 0)
            for dim, r in fused
        )
        if col_ok and row_ok and fused_ok:
            ok.append(n)
    return ok


def name_seed(name: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "little") & ((1 << 63) - 1)


class RHT:
    """U = blockdiag(Had_b) diag(s) on dimension n (identity with all +1 signs when b == 1)."""

    def __init__(self, n: int, seed: int, max_block: int | None = None, device="cpu"):
        import torch
        self.n = n
        self.b = pow2_block(n, max_block)
        if self.b == 1:
            self.signs = torch.ones((n,), device=device, dtype=torch.float32)
        else:
            g = torch.Generator().manual_seed(seed)
            self.signs = (torch.randint(0, 2, (n,), generator=g) * 2 - 1).to(device=device, dtype=torch.float32)
        self._signs_cache: dict = {}

    def to(self, device):
        self.signs = self.signs.to(device)
        cache = getattr(self, "_signs_cache", None)
        if cache is not None:
            cache.clear()
        else:
            self._signs_cache = {}
        return self

    def _signs_for(self, x: torch.Tensor) -> torch.Tensor:
        if self.signs.dtype == x.dtype and self.signs.device == x.device:
            return self.signs
        cache = getattr(self, "_signs_cache", None)
        if cache is None:
            cache = {}
            self._signs_cache = cache
        key = (x.device, x.dtype)
        s = cache.get(key)
        if s is None:
            s = self.signs.to(device=x.device, dtype=x.dtype)
            cache[key] = s
        return s

    def _had(self, x: torch.Tensor) -> torch.Tensor:
        import torch
        if self.b == 1:
            return x
        shp = x.shape
        if x.dtype == torch.float64:
            # Multiply by exact +/-1 entries first and scale by 1/sqrt(b) afterwards so FMA BLAS dgemm
            # preserves exact row cancellations (matching butterfly FWHT) instead of leaving ~1e-18
            # TwoProd residuals when sqrt(b) is irrational (e.g. b=128).
            h = _hadamard_pm1(self.b, x.device, x.dtype)
            return ((x.reshape(*shp[:-1], self.n // self.b, self.b) @ h) * (1.0 / math.sqrt(self.b))).reshape(shp)
        h = hadamard_matrix(self.b, x.device, x.dtype)
        return (x.reshape(*shp[:-1], self.n // self.b, self.b) @ h).reshape(shp)

    def fwd(self, x: torch.Tensor) -> torch.Tensor:
        """U x along the last dim."""
        if self.b == 1:
            return x
        if x.is_cuda and 2 <= self.b <= 4096:
            import torch
            if x.dtype == torch.float64:
                fn = _cuda_fwht_fp64(x.device)
                if fn is not None:
                    shp = x.shape
                    x3 = x.contiguous().reshape(1, -1, self.n)
                    return fn(x3, self._signs_for(x).contiguous(), self.b, False).reshape(shp)
        return self._had(x * self._signs_for(x))

    def inv(self, y: torch.Tensor) -> torch.Tensor:
        """U^T y along the last dim."""
        if self.b == 1:
            return y
        if y.is_cuda and 2 <= self.b <= 4096:
            import torch
            if y.dtype == torch.float64:
                fn = _cuda_fwht_fp64(y.device)
                if fn is not None:
                    shp = y.shape
                    y3 = y.contiguous().reshape(1, -1, self.n)
                    return fn(y3, self._signs_for(y).contiguous(), self.b, True).reshape(shp)
        return self._had(y) * self._signs_for(y)


def _cuda_fwht_fp64(device):
    """Return the compiled CUDA exact-FP64 FWHT op on sm_80+ when enabled, else None."""
    import os
    if os.environ.get("FITQ_FWHT_FP64", "1").strip().lower() in ("0", "off", "false"):
        return None
    try:
        from fitq.convert.runtime.build import cuda_fast_ops
        ext = cuda_fast_ops(device)
    except Exception:
        return None
    return getattr(ext, "fwht_fp64", None) if ext is not None else None


def fwht_fp64_cpu(x: torch.Tensor, signs: torch.Tensor, block: int, is_inv: bool = False) -> torch.Tensor:
    """Exact FP64 Sylvester FWHT along last dim with fused +/-1 signs (CPU/reference butterfly).

    Supports ``x`` of shape ``[Bx, R, N]`` and ``signs`` of shape ``[N]`` or ``[B, N]`` (broadcasting
    ``Bx == 1`` across ``B`` when ``signs`` is 2-D). Matches dense ``hadamard_matrix(block, fp64)``
    to ``<= 1e-14`` max abs error.
    """
    import torch

    if block == 1:
        if signs.dim() == 2 and x.shape[0] == 1 and signs.shape[0] > 1:
            return x.expand(signs.shape[0], -1, -1).clone()
        return x.clone()
    assert block > 0 and (block & (block - 1)) == 0, f"block must be power of two, got {block}"
    Bx, R, N = x.shape
    assert N % block == 0, (N, block)
    s = signs.to(device=x.device, dtype=torch.float64)
    y = x.to(dtype=torch.float64)
    if s.dim() == 2:
        if Bx == 1 and s.shape[0] > 1:
            y = y.expand(s.shape[0], R, N)
        s_b = s.unsqueeze(1)
    else:
        s_b = s.view(1, 1, N)
    if not is_inv:
        y = y * s_b
    B_out = y.shape[0]
    nb = N // block
    v = y.reshape(B_out, R, nb, block).clone()
    stride = 1
    while stride < block:
        v_pair = v.view(B_out, R, nb, block // (2 * stride), 2, stride)
        a = v_pair[..., 0, :].clone()
        b_t = v_pair[..., 1, :].clone()
        v_pair[..., 0, :] = a + b_t
        v_pair[..., 1, :] = a - b_t
        stride <<= 1
    v.mul_(1.0 / math.sqrt(float(block)))
    out = v.reshape(B_out, R, N)
    if is_inv:
        out = out * s_b
    return out


def fwht_fp64_batched(x: torch.Tensor, signs: torch.Tensor, block: int, is_inv: bool = False) -> torch.Tensor:
    """Batched exact FP64 RHT along last dim using warp-shuffle CUDA FWHT when available, else exact fallback.

    ``x`` has shape ``[Bx, R, N]`` (fp64), ``signs`` has shape ``[N]`` or ``[B, N]`` (fp64).
    """
    import torch

    if block == 1:
        if signs.dim() == 2 and x.shape[0] == 1 and signs.shape[0] > 1:
            return x.to(dtype=torch.float64).expand(signs.shape[0], -1, -1).clone()
        return x.to(dtype=torch.float64)
    x64 = x.to(dtype=torch.float64).contiguous()
    s64 = signs.to(device=x64.device, dtype=torch.float64).contiguous()
    if x64.is_cuda and 2 <= block <= 4096:
        fn = _cuda_fwht_fp64(x64.device)
        if fn is not None:
            return fn(x64, s64, int(block), bool(is_inv))
    # Exact fallback: dense Hadamard matmul on large blocks / CPU (matches fwht_fp64_cpu to <= 1e-14)
    Bx, R, N = x64.shape
    nb = N // block
    s_b = s64.unsqueeze(1) if s64.dim() == 2 else s64.view(1, 1, N)
    if s64.dim() == 2 and Bx == 1 and s64.shape[0] > 1:
        y = x64 * s_b if not is_inv else x64.expand(s64.shape[0], R, N)
    else:
        y = x64 * s_b if not is_inv else x64
    B_out = y.shape[0]
    h = _hadamard_pm1(block, x64.device, torch.float64)
    out = ((y.reshape(B_out, R, nb, block) @ h) * (1.0 / math.sqrt(float(block)))).reshape(B_out, R, N)
    if is_inv:
        out = out * s_b
    return out


# Weight / Hessian rotations are done in fp64 (exact to ~1e-16; FP64 is full rate on GA100) so that a
# rotate -> identity-quantise -> unrotate round trip reproduces the original weights.
def rotate_weight(W: torch.Tensor, U: RHT, V: RHT) -> torch.Tensor:
    """V W U^T for W [m, n]."""
    return V.fwd(U.fwd(W.double()).T).T.to(W.dtype)  # rows: w U^T == (U w^T)^T ; columns: V (.)


def unrotate_weight(Wr: torch.Tensor, U: RHT, V: RHT) -> torch.Tensor:
    """V^T Wr U."""
    return V.inv(U.inv(Wr.double()).T).T.to(Wr.dtype)


def rotate_hessian(H: torch.Tensor, U: RHT) -> torch.Tensor:
    """U H U^T."""
    n = int(H.shape[0])
    if H.is_cuda and n >= 8192:
        import torch
        step = 2048
        out_dev = H.device
        try:
            from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info
            free_b, _ = _cap_mem_get_info(H.device)
            if free_b < n * n * 8 * 2 + (2 << 30):
                out_dev = torch.device("cpu")
        except Exception:
            pass
        out = torch.empty((n, n), dtype=torch.float64, device=out_dev)
        for r0 in range(0, n, step):
            r1 = min(n, r0 + step)
            chunk = U.fwd(H[r0:r1].double())
            out[r0:r1] = chunk.to(out_dev) if out_dev != H.device else chunk
            del chunk
        res = torch.empty_like(H)
        for c0 in range(0, n, step):
            c1 = min(n, c0 + step)
            col_t = out[:, c0:c1].T.contiguous()
            if out_dev != H.device:
                col_t = col_t.to(H.device)
            res[:, c0:c1] = U.fwd(col_t).to(H.dtype).T
            del col_t
        del out
        return res
    return U.fwd(U.fwd(H.double()).T).T.to(H.dtype)


def _from_signs(cls, neg: torch.Tensor, block: int, device="cpu") -> "RHT":
    """The rotation of stored sign bits (neg[i] True = sign -1) with Hadamard block `block`."""
    import torch
    self = cls.__new__(cls)
    self.n = int(neg.numel())
    assert block > 0 and block & (block - 1) == 0 and self.n % block == 0, (self.n, block)
    self.b = int(block)
    self.signs = (1.0 - 2.0 * neg.to(torch.float32)).to(device)
    self._signs_cache = {}
    return self


RHT.from_signs = classmethod(_from_signs)


class Rotations:
    """Deterministic RHT per key: one per input group ('L<l>.in.<leader>', shared by the linears that read the same
    tensor) and per output ('L<l>.out.<name>'); signs drawn from sha256(f'{seed}:{key}'). max_block_in / _out cap the
    Hadamard block of '.in.' / '.out.' keys (None = the largest power of two dividing the width).
    tp_div (1 | 2 | 4) caps column-sharded input projections (o_proj, down_proj, out_proj, down) via tp_safe_block so
    --tp N shards never split a Hadamard block."""

    def __init__(self, seed: int, device, max_block_in: int | None = None, max_block_out: int | None = None,
                 tp_div: int = 1, tp_spec=None, max_block_in_sharded: int | None = None):
        self.tp_div = validate_tp_safe(tp_div)
        self.tp_spec = tp_spec
        self.seed, self.device = seed, device
        self.max_in, self.max_out = max_block_in, max_block_out
        self.max_in_sharded = validate_rot_in_sharded_max(max_block_in_sharded)
        self.cache = {}

    def get(self, key: str, n: int) -> RHT:
        if key not in self.cache:
            if ".in." in key:
                if is_tp_col_sharded(key, tp_spec=self.tp_spec):
                    cap = sharded_rot_in_cap(self.max_in, self.max_in_sharded)
                    mb = tp_safe_block(n, self.tp_div, cap) if self.tp_div > 1 else cap
                else:
                    mb = self.max_in
            elif ".out." in key:
                if self.tp_div > 1 and is_tp_row_sharded(key, tp_spec=self.tp_spec):
                    mb = tp_safe_block(n, self.tp_div, self.max_out)
                else:
                    mb = self.max_out
            else:
                raise KeyError(f"rotation key {key!r} is neither an input ('.in.') nor an output ('.out.') key")
            self.cache[key] = RHT(n, name_seed(key, self.seed), mb, self.device)
        r = self.cache[key]
        if r.n != n:
            raise ValueError(f"rotation {key}: width {n} != {r.n} of its first use (shared input group mismatch)")
        return r
