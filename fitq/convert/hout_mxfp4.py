# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Immutable MXFP4 staging for grouped H_out. No persistent conversion state."""
from functools import lru_cache
import hashlib

import numpy as np
import torch

from fitq.format.blockfp import BlockFPError
from fitq.format.blockfp_gpu import _get_cpu_mxfp4_np_luts, dequant_mxfp4


@lru_cache(None)
def _pairs(device):
    # One int32 holds two native-order BF16 bit patterns, including signed zero.
    pair, scale = _get_cpu_mxfp4_np_luts()
    with np.errstate(over="ignore"):
        values = pair[None] * scale[:255, None, None]
    invalid = ~np.isfinite(values).all(-1)
    data = np.broadcast_to(np.arange(256, dtype=np.uint8), invalid.shape).copy()
    data[invalid] = 0
    scales = np.broadcast_to(np.arange(255, dtype=np.uint8)[:, None], (255, 16)).copy()
    expected = dequant_mxfp4(data, scales, device="cpu", dtype=torch.bfloat16).view(torch.int32)
    table = dequant_mxfp4(data, scales, device=device, dtype=torch.bfloat16).view(torch.int32)
    if not torch.equal(table.cpu(), expected):
        raise BlockFPError("MXFP4 device and host BF16 decoders disagree")
    return table.flatten(), invalid


def _validate(data, scale, invalid):
    if (scale == 255).any():
        raise BlockFPError("mxfp4 scale byte is 0xFF (E8M0 NaN)")
    high = scale >= 253
    if high.any() and invalid[scale[high, None], data.reshape(*scale.shape, 16)[high]].any():
        raise BlockFPError("mxfp4 dequantized weight contains non-finite values")


class PackedExperts:
    def __init__(self, sources, *, lazy, inter, hidden, count, store=None, tag=None):
        from fitq.convert.shared_experts import SharedTensorSpec

        if (hidden % 32 or inter % 32 or count < 1 or
                any(len(sources[k]) != count for k in ("w1", "w3", "w2"))):
            raise BlockFPError("invalid MXFP4 expert dimensions")
        self.shapes = ((count, 2 * inter, hidden), (count, hidden, inter))
        specs = [SharedTensorSpec(k, (e, n, d // div), torch.uint8)
                 for prefix, (e, n, d) in zip(("gu", "dn"), self.shapes)
                 for k, div in ((prefix, 2), (prefix + "_scale", 32))]
        specs.append(SharedTensorSpec("digest", (32,), torch.uint8))

        def digest(dst):
            h = hashlib.sha256()
            for spec in specs[:-1]:
                h.update(memoryview(dst[spec.name].numpy()).cast("B"))
            return torch.tensor(list(h.digest()), dtype=torch.uint8, device="cpu")

        def fill(dst):
            invalid = _pairs(torch.device("cpu"))[1]
            for i in range(count):
                for key, prefix, rows in (("w1", "gu", slice(None, inter)), ("w3", "gu", slice(inter, None)),
                                          ("w2", "dn", slice(None))):
                    src = sources[key][i]
                    data, scale = src.raw_bytes()[:2] if lazy else src
                    target = dst[prefix][i, rows].numpy()
                    scales = dst[prefix + "_scale"][i, rows].numpy()
                    for a, b in ((data, target), (scale, scales)):
                        if a.shape != b.shape or a.dtype not in (np.uint8, np.int8):
                            raise BlockFPError(f"invalid MXFP4 {key} bytes for expert {i}")
                        b[:] = a.view(np.uint8)
                    _validate(target, scales, invalid)
            if store is not None:
                dst["digest"].copy_(digest(dst))

        if store is None:
            self._parts = {s.name: torch.empty(s.shape, dtype=s.dtype, device="cpu") for s in specs[:-1]}
            fill(self._parts)
        else:
            self._parts, created = store.get_or_create(f"{tag}_mx4", specs, fill)
            if not created and not torch.equal(digest(self._parts), self._parts["digest"]):
                raise BlockFPError("MXFP4 shared expert checksum mismatch")

    def chunk(self, start, stop, device, upload):
        table, _ = _pairs(torch.device(device))
        result = []
        for prefix, (_, n, d) in zip(("gu", "dn"), self.shapes):
            out = torch.empty((stop-start, n, d), device=device, dtype=torch.bfloat16)
            pairs = out.view(torch.int32).flatten()
            data = self._parts[prefix][start:stop].view(-1, 16)
            scales = self._parts[prefix + "_scale"][start:stop].reshape(-1, 1)
            # Bound index and transfer scratch independently of the GEMM chunk.
            tile = 1 << 17
            for a in range(0, len(data), tile):
                b = min(a + tile, len(data))
                u = upload(data[a:b], device, non_blocking=True)
                s = upload(scales[a:b], device, non_blocking=True)
                indices = u.to(torch.int32).add_(s.to(torch.int32), alpha=256)
                torch.index_select(table, 0, indices.flatten(), out=pairs[a*16:b*16])
                del u, s, indices
            result.append(out)
        return tuple(result)
