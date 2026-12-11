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
_XOR_CACHE: dict = {}


def _xor_index(b: int, device) -> "torch.Tensor":
    import torch
    key = (int(b), str(device))
    idx = _XOR_CACHE.get(key)
    if idx is None:
        r = torch.arange(int(b), dtype=torch.long, device=device)
        idx = r[:, None] ^ r[None, :]
        _XOR_CACHE[key] = idx
    return idx


def fwht_1d(x: "torch.Tensor", *, normalize: bool = False) -> "torch.Tensor":
    """Iterative butterfly Walsh-Hadamard transform along the last power-of-two dimension.

    With ``normalize=False``, applies the unnormalized Sylvester matrix ``S_b``; with
    ``normalize=True``, applies the orthonormal matrix ``H_b = S_b / sqrt(b)``, matching
    ``hadamard_matrix(b)`` up to floating-point associativity.
    """
    import torch
    n = int(x.shape[-1])
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"fwht_1d requires power-of-two length, got {n}")
    y = x.clone()
    if n == 1:
        return y
    lead = x.shape[:-1]
    h = 1
    while h < n:
        y2 = y.reshape(*lead, n // (2 * h), 2, h)
        a = y2[..., 0, :]
        b = y2[..., 1, :]
        y = torch.cat((a + b, a - b), dim=-1).reshape(*lead, n)
        h *= 2
    if normalize:
        y = y * (1.0 / math.sqrt(n))
    return y


def dyadic_hout_from_diag(d: "torch.Tensor", damp_out: float, v_block: int) -> "torch.Tensor":
    """Closed-form rotated block-diagonal ``H_out`` from a diagonal empirical output Fisher vector ``d [..., M]``.

    Mirrors ``rotate_blocks(prepare_hout_blocks(diag_embed(d), damp_out), signs, v_block=b)`` in ``O(M log b)``
    via the exact Sylvester Hadamard identity:

        (H_b diag(d_prep) H_b)_{u,v} = (1 / b) * (S_b d_prep)_{u ^ v}

    Random output signs ``sigma_out`` cancel identically on diagonal matrices, reducing per-expert storage
    from ``[E, M/b, b, b]`` to a compact ``[E, M]`` vector while preserving exact intra-block covariances.
    Returns FP64 blocks of shape ``[..., M // blk, blk, blk]`` where ``blk = max(16, int(v_block))``.
    """
    import torch
    M = int(d.shape[-1])
    vb = int(v_block)
    if vb <= 0 or (vb & (vb - 1)) != 0 or M % vb != 0:
        raise ValueError(f"v_block {vb} must be a power of two dividing M={M}")
    blk = max(16, vb)
    if M % blk != 0:
        raise ValueError(f"M={M} must be a multiple of {blk} for two-sided rounding")

    dg = d.double()
    dead = dg <= 0
    keep_f = (~dead).double()
    sum_live = (dg * keep_f).sum(dim=-1, keepdim=True)
    cnt_live = keep_f.sum(dim=-1, keepdim=True)
    mean_live = torch.where(cnt_live > 0, sum_live / cnt_live.clamp_min(1.0), torch.ones_like(sum_live))
    d_prep = torch.where(dead, torch.ones_like(dg), dg / mean_live.clamp_min(1e-30)) + float(damp_out)
    lead = d_prep.shape[:-1]
    if vb == 1:
        return torch.diag_embed(d_prep.reshape(*lead, M // blk, blk))
    d_hat = fwht_1d(d_prep.reshape(*lead, M // vb, vb), normalize=False)
    idx = _xor_index(vb, d_prep.device)
    hb = d_hat[..., idx] * (1.0 / float(vb))
    if vb == blk:
        return hb
    g = blk // vb
    nb = M // blk
    out = torch.zeros(*lead, nb, blk, blk, dtype=torch.float64, device=d_prep.device)
    hb_g = hb.reshape(*lead, nb, g, vb, vb)
    for k in range(g):
        s = k * vb
        out[..., s:s + vb, s:s + vb] = hb_g[..., k, :, :]
    return out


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
    ".gate", ".gate_up",
    ".lm_head",
)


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
        extra = getattr(tp_spec, "col_sharded", ()) if not isinstance(tp_spec, dict) else (tp_spec.get("col_sharded") or ())
        return stripped.endswith(UNIVERSAL_TP_COL_SHARDED_SUFFIXES + tuple(extra))
    return stripped.endswith(TP_COL_SHARDED_SUFFIXES)


def is_tp_row_sharded(key: str, tp_spec=None) -> bool:
    """True when an output rotation key belongs to a row-sharded (column-parallel) projection."""
    if ".out." not in key:
        return False
    stripped = _strip_wrapper_suffix(key, tp_spec=tp_spec)
    if tp_spec is not None:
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
                 tp_div: int = 1, tp_spec=None):
        self.tp_div = validate_tp_safe(tp_div)
        self.tp_spec = tp_spec
        self.seed, self.device = seed, device
        self.max_in, self.max_out = max_block_in, max_block_out
        self.cache = {}

    def get(self, key: str, n: int) -> RHT:
        if key not in self.cache:
            if ".in." in key:
                if self.tp_div > 1 and is_tp_col_sharded(key, tp_spec=self.tp_spec):
                    mb = tp_safe_block(n, self.tp_div, self.max_in)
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
