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


TP_COL_SHARDED_SUFFIXES = (
    ".o_proj", ".down_proj", ".out_proj", ".down", ".wo_ud", ".wo",
    ".shared_down_proj", ".w2", ".wo_b",
)
TP_ROW_SHARDED_SUFFIXES = (
    ".q_proj", ".k_proj", ".v_proj", ".qkv_proj",
    ".q_b_proj", ".kv_b_proj",
    ".gate_proj", ".up_proj", ".gate_up_proj",
    ".in_proj_qkv", ".in_proj_z",
    ".wq", ".wq_b", ".wk", ".wv", ".wqkv", ".w1", ".w3", ".w13",
    ".wo_a",
    ".wq_du", ".wk_dv", ".wv_dv",
    ".up", ".shared_up_proj", ".gate", ".gate_up",
    ".lm_head",
)
DEFAULT_TP_CANDIDATES = (1, 2, 3, 4, 6, 8, 12, 16)


def validate_tp_safe(tp_div: int) -> int:
    """Validate --tp-safe N: accepts any positive integer N >= 1."""
    if isinstance(tp_div, bool) or not isinstance(tp_div, int) or tp_div < 1:
        raise ValueError(f"tp_div must be a positive integer >= 1, got {tp_div!r}")
    return int(tp_div)


def pow2_block(n: int, max_block: int | None = None) -> int:
    b = n & (-n)
    if max_block:
        b = min(b, max_block)
    return b


def _strip_linear_wrapper(key: str) -> str:
    """Strip wrapper submodule suffix (e.g. Inkling's ``self_attn.o_proj.linear``) before TP suffix checks."""
    return key[:-len(".linear")] if key.endswith(".linear") else key


def is_tp_col_sharded(key: str) -> bool:
    """True when an input rotation key belongs to a column-sharded (row-parallel) projection."""
    return ".in." in key and _strip_linear_wrapper(key).endswith(TP_COL_SHARDED_SUFFIXES)


def is_tp_row_sharded(key: str) -> bool:
    """True when an output rotation key belongs to a row-sharded (column-parallel) projection."""
    return ".out." in key and _strip_linear_wrapper(key).endswith(TP_ROW_SHARDED_SUFFIXES)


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
) -> list[int]:
    """Return TP degrees in ``candidates`` supported natively without cross-shard Hadamard mixing.

    Each entry in ``col_sharded`` is ``(K, rot_in)`` for a column-sharded projection; each optional
    entry in ``row_sharded`` is ``(N, rot_out)`` for a row-sharded projection (FORMAT.md §7.2).
    TP degree N is natively compatible iff for every projection ``dim % N == 0`` and ``(dim // N) % rot == 0``.
    """
    all_pairs = list(col_sharded) + (list(row_sharded) if row_sharded else [])
    if not all_pairs:
        return [1]
    ok: list[int] = []
    for n in candidates:
        if n == 1:
            ok.append(1)
            continue
        if all((dim % n == 0) and ((dim // n) % max(1, r) == 0) for dim, r in all_pairs):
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

    def to(self, device):
        self.signs = self.signs.to(device)
        return self

    def _had(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        h = hadamard_matrix(self.b, x.device, x.dtype)
        return (x.reshape(*shp[:-1], self.n // self.b, self.b) @ h).reshape(shp)

    def fwd(self, x: torch.Tensor) -> torch.Tensor:
        """U x along the last dim."""
        return self._had(x * self.signs.to(x.dtype))

    def inv(self, y: torch.Tensor) -> torch.Tensor:
        """U^T y along the last dim."""
        return self._had(y) * self.signs.to(y.dtype)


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
            free_b, _ = torch.cuda.mem_get_info(H.device)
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
    return self


RHT.from_signs = classmethod(_from_signs)


class Rotations:
    """Deterministic RHT per key: one per input group ('L<l>.in.<leader>', shared by the linears that read the same
    tensor) and per output ('L<l>.out.<name>'); signs drawn from sha256(f'{seed}:{key}'). max_block_in / _out cap the
    Hadamard block of '.in.' / '.out.' keys (None = the largest power of two dividing the width).
    tp_div (1 | 2 | 4) caps column-sharded input projections (o_proj, down_proj, out_proj, down) via tp_safe_block so
    --tp N shards never split a Hadamard block."""

    def __init__(self, seed: int, device, max_block_in: int | None = None, max_block_out: int | None = None,
                 tp_div: int = 1):
        self.tp_div = validate_tp_safe(tp_div)
        self.seed, self.device = seed, device
        self.max_in, self.max_out = max_block_in, max_block_out
        self.cache = {}

    def get(self, key: str, n: int) -> RHT:
        if key not in self.cache:
            if ".in." in key:
                if self.tp_div > 1 and is_tp_col_sharded(key):
                    mb = tp_safe_block(n, self.tp_div, self.max_in)
                else:
                    mb = self.max_in
            elif ".out." in key:
                if self.tp_div > 1 and is_tp_row_sharded(key):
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
