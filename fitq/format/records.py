# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""In-memory records of FITQ 2.0 stored tensors: the contract between the converter (fitq.convert.driver /
fitq.convert.layer) and the file writer / reader (fitq.format.writer / fitq.format.reader). Every record holds
exactly the bits the checkpoint stores (host tensors).

Naming: `name` = the checkpoint tensor name the record replaces (e.g. 'model.language_model.layers.3.mlp.down_proj.weight');
routed experts: one record per expert and kind, named '<layers><l>.<experts>.<e>.gate_up' ([2I, H], gate
rows first) and '...<experts>.<e>.down' ([H, I]), using the model settings' record_names() (recorded in meta.names).
Sign vectors are records of their own, keyed by the converter's rotation key ('L<l>.in.<leader>' input groups,
'L<l>.in.<experts>.<e>.down', 'HEAD.in.lm_head'); a packed / plain8 tensor names its input-sign key and carries its own
output-side bits. Lookup tables stored row by row (int8row / packedrow) are fitq.format.tables.TableRowsTensor records.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass
class SignVector:
    """Stored sign bits of one rotation: bit 1 = multiply by -1 (signs == -1). block = Hadamard block size."""
    key: str
    neg: torch.Tensor          # bool [n]
    block: int


@dataclass
class PackedTensor:
    """A matrix in a FITQ 2.0 packed trellis code, rotated basis W~ = V W U^T.
    states: int64 [N/16, K/16, nsteps] = the encoder's state of every step of every 16 x 16 tile (row-major
    tiles, row-major steps; transposed to input-major [K/16, N/16, W] on disk).
    s_row: fp32 [N] normal non-zero row scales. code: fitq.format.codes.CodeChoice.describe()."""
    name: str
    layer: int
    shape: tuple
    code: dict
    states: torch.Tensor
    s_row: torch.Tensor
    sign_in: str | None        # key of the input SignVector (None: rot_in = 1)
    rot_in: int
    out_neg: torch.Tensor | None   # bool [N] output-side sign bits (None: rot_out = 1)
    rot_out: int
    role: str = ""
    stats: dict = field(default_factory=dict)


@dataclass
class Plain8Tensor:
    """Plain 8-bit: u8 [N, K] (q = u - 128) of the rotated matrix, fp32 row scale [N]."""
    name: str
    layer: int
    shape: tuple
    u8: torch.Tensor
    s_row: torch.Tensor
    sign_in: str | None
    rot_in: int
    out_neg: torch.Tensor | None
    rot_out: int
    role: str = ""
    stats: dict = field(default_factory=dict)


@dataclass
class ExactTensor:
    """Stored as shipped: the checkpoint tensor, its dtype and shape. dtype: the safetensors name of ``tensor``'s bytes
    where torch's dtype does not say it. block_float: see fitq.format.block_float."""
    name: str
    tensor: torch.Tensor
    role: str = "exact"
    dtype: str | None = None
    block_float: dict | None = None


def stored_record_bytes(r) -> int:
    """Resident size of a stored record in bytes: numel x element_size summed over its tensor fields.

    Duck-typed on the fields (anything with .numel() and .element_size() counts; names, codes, dicts,
    floats and None are skipped) so this module stays importable without torch.
    """
    if not is_dataclass(r):
        return 0
    total = sum(int(t.nbytes) for t in getattr(r, "parts", {}).values())
    for f in fields(r):
        v = getattr(r, f.name, None)
        numel = getattr(v, "numel", None)
        esz = getattr(v, "element_size", None)
        if callable(numel) and callable(esz):
            total += int(numel()) * int(esz())
    return total
