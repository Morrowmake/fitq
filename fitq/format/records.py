# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""In-memory records of the stored tensors: the contract between the converter (fitq.convert.driver / fitq.convert.layer) and
the file writer / reader (fitq.format.container). Every record holds exactly the bits the file stores (host tensors).

Naming: `name` = the checkpoint tensor name the record replaces (e.g. 'model.language_model.layers.3.mlp.down_proj.weight');
routed experts: one record per expert and kind, named '<layers><l>.<experts>.<e>.gate_up' ([2I, H], gate
rows first) and '...<experts>.<e>.down' ([H, I]), using the model settings' record_names() (non-default names are
recorded in meta.names).
Sign vectors are records of their own, keyed by the converter's rotation key ('L<l>.in.<leader>' input groups,
'L<l>.in.<experts>.<e>.down', 'head.in'); a packed / plain tensor names its input-sign key and carries its own
output-side bits. Lookup tables stored row by row (int8row / int6row / packed4row / packedrow) are
fitq.format.tables.TableRowsTensor records.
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
    """A matrix in a packed code, rotated basis W~ = V W U^T.
    states: int64 [N/16, K/16, nsteps] = the encoder's L-bit state of every step of every 16 x 16 tile (row-major
    tiles, row-major steps); the stream symbol of step t is states & (2^kS - 1) and every state is the L-bit window of
    the circular stream ending at bit (t + 1) kS (the writer checks this: tail-biting).
    s_row: fp16 [N]. code: fitq.format.codes.CodeChoice.describe() (code name, unit, centre, L, kS, V, ...)."""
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
    """Plain 8-bit: u8 [N, K] (q = u - 128) of the rotated matrix, fp16 row scale [N]."""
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
class Plain6Tensor:
    """Plain 6-bit (SPEC §5.8): u6 values uint8 [N, K] (0..63, q = u - 32) of the rotated matrix, fp16 row
    scale [N]; stored packed as int6row's u6 part."""
    name: str
    layer: int
    shape: tuple
    u6: torch.Tensor
    s_row: torch.Tensor
    sign_in: str | None
    rot_in: int
    out_neg: torch.Tensor | None
    rot_out: int
    role: str = ""
    stats: dict = field(default_factory=dict)


@dataclass
class ExactTensor:
    """Stored as shipped: the checkpoint tensor, its dtype and shape."""
    name: str
    tensor: torch.Tensor
    role: str = "exact"


@dataclass
class NVFP4Tensor:
    """A matrix kept as released in NVFP4 (kind nvfp4, SPEC §5.10): data uint8 [N, K/2] (two E2M1 values a
    byte, low nibble first), scale uint8 [N, K/16] (E4M3 bytes), tensor_scale (an fp32 value >= 0). Original basis,
    no rotation (fitq.format.blockfp)."""
    name: str
    layer: int
    shape: tuple
    data: torch.Tensor
    scale: torch.Tensor
    tensor_scale: float
    role: str = ""
    stats: dict = field(default_factory=dict)


@dataclass
class MXFP8Tensor:
    """A matrix kept as released in MXFP8 (kind mxfp8, SPEC §5.11): data uint8 [N, K] (elem E4M3 / E5M2
    bytes), scale uint8 [N, K/32] (E8M0 bytes). Original basis, no rotation (fitq.format.blockfp)."""
    name: str
    layer: int
    shape: tuple
    elem: str
    data: torch.Tensor
    scale: torch.Tensor
    role: str = ""
    stats: dict = field(default_factory=dict)


def stored_record_bytes(r) -> int:
    """Resident size of a stored record in bytes: numel x element_size summed over its tensor fields.

    This is what a RAM budget for held records should count. `math.prod(r.shape)` counts ELEMENTS and
    under-estimates by the element size (1 B plain8 / mxfp8, 0.5 B nvfp4, 2-4 B bf16/fp32 sources, int64
    packed states); the async-commit gates in the converter multiply a resident estimate by ~2x for the
    write path, so an elements-only estimate can admit async commits a byte-true estimate would decline.

    Duck-typed on the fields (anything with .numel() and .element_size() counts; names, codes, dicts,
    floats and None are skipped) so this module stays importable without torch.
    """
    if not is_dataclass(r):
        return 0
    total = 0
    for f in fields(r):
        v = getattr(r, f.name, None)
        numel = getattr(v, "numel", None)
        esz = getattr(v, "element_size", None)
        if callable(numel) and callable(esz):
            total += int(numel()) * int(esz())
    return total
