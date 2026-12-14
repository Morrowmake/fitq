# SPDX-License-Identifier: Apache-2.0
"""Standalone experimental split LDLQ block in GPTQModel's [input, output] layout."""
from __future__ import annotations

import torch

from fitq.convert.enc.split_experimental import _params, decode_states, encode_tiles
from fitq.format.specs.t4.spec import K0, K1


@torch.no_grad()
def encode_ldlq_block(weight: torch.Tensor, comp: torch.Tensor, srow: torch.Tensor, *,
                      qmode: int, bits: int, keep: int, unit: float, reference: bool = False,
                      cuda_baseline: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode one corrected [16, out] block using per-output scales [out].

    Returns reconstructed weights, weight minus reconstruction, and unpacked
    states [out/16, 64]. CPU and reference=True use Torch. CUDA synchronizes
    to check block status and raises on unresolved tiles.
    """
    delta, centre, unit = _params(qmode, bits, unit)
    if type(keep) is not int or not 1 <= keep <= 2048:
        raise ValueError("keep must be an integer in 1..2048")
    if weight.ndim != 2 or weight.size(0) != 16 or not weight.size(1) or weight.size(1) % 16:
        raise ValueError("expected weight [16, out] with positive out divisible by 16")
    out = weight.size(1)
    if comp.shape != weight.shape or srow.shape != (out,):
        raise ValueError("expected comp [16, out] and srow [out]")
    if weight.device.type not in ("cpu", "cuda") or any(
        t.device != weight.device or t.dtype != torch.float32 for t in (weight, comp, srow)
    ):
        raise ValueError("expected fp32 inputs on one CPU or CUDA device")
    if cuda_baseline and (reference or not weight.is_cuda):
        raise ValueError("cuda_baseline requires CUDA input and reference=False")
    if not bool((torch.isfinite(srow) & (srow > 0)).all()):
        raise ValueError("srow must be finite and positive")

    if reference or not weight.is_cuda:
        # Tensor-core order matches ldlq_load_tile and ldlq_finalize_tile.
        rows = (weight + comp) / srow
        tiles = rows.reshape(2, 4, 2, -1, 2, 8).permute(3, 5, 1, 4, 0, 2)
        params = dict(qmode=qmode, bits=bits, unit=unit)
        states = encode_tiles(tiles.reshape(-1, 64, 4), keep=keep, reference=True, **params)
        values = decode_states(states, **params).reshape_as(tiles)
        quant = values.permute(4, 2, 5, 0, 3, 1).reshape_as(weight) * srow
        diff = weight - quant
        if not bool(torch.isfinite(quant).all()):
            raise RuntimeError("non-finite split LDLQ weights")
    else:
        if torch.cuda.get_device_capability(weight.device) != (12, 0):
            raise RuntimeError("compiled split search requires SM120")
        from fitq.convert.enc._split_cuda import load

        quant = weight.new_empty(weight.shape)
        diff = torch.empty_like(quant)
        states = weight.new_empty((out // 16, 64), dtype=torch.int64)
        status = weight.new_zeros(1, dtype=torch.int32)
        fv = torch.tensor(K0 + K1, dtype=torch.int64, device="cpu")
        load().encode_ldlq_block(
            weight, comp, srow, quant, diff, states, status,
            qmode, bits - 2, 1, delta, keep, fv, centre, unit, not cuda_baseline,
        )
        error = status.item()
        if error & 1:
            raise ValueError("non-finite split targets")
        if error & 4:
            raise RuntimeError("non-finite split LDLQ weights")
        if error:
            raise RuntimeError(f"CUDA split LDLQ search unresolved (status {error})")
    if not bool(torch.isfinite(diff).all()):
        raise RuntimeError("non-finite split LDLQ residual")
    return quant, diff, states
