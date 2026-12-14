# SPDX-License-Identifier: Apache-2.0
"""Experimental 64-step Q2/Q3 split search on unpacked tiles.

Each int64 state holds the 32-bit coarse shift register and, at 3 bpw,
one fine bit per lane at bit positions 32, 36, 40 and 44. These states
are internal search results and have no serialized format.
"""
from __future__ import annotations

import math
from ctypes import c_float

import torch

from fitq.format.specs.t4.spec import K0, K1

_MASK = 0xFFFFFF
_NIBBLES = 0x0F0F0F0F


def _params(qmode, bits, unit):
    if type(qmode) is not int or qmode not in (2, 3):
        raise ValueError("qmode must be 2 or 3")
    if type(bits) is not int or bits not in (2, 3):
        raise ValueError("bits must be 2 or 3")
    unit = c_float(unit).value
    if not math.isfinite(unit) or unit <= 0:
        raise ValueError("unit must be positive and finite in fp32")
    delta = 0 if bits == 2 else (6 if qmode == 2 else 8)
    return delta, (15 * qmode + delta) / 2, unit


def _word(state, qmode, k0, k1):
    product = state * k0
    word = (product & _NIBBLES) + ((product >> 4) & _NIBBLES)
    if qmode == 3:
        word += (state * k1) & _NIBBLES
    return word


def _lanes(states, qmode):
    k0, k1 = torch.tensor((K0, K1), device=states.device).repeat(1, 16)
    word = _word(states & 0xFFFFFFFF, qmode, k0, k1)
    return torch.stack([(word >> (8 * v)) & 255 for v in range(4)], -1)


def decode_states(states: torch.Tensor, *, qmode: int, bits: int, unit: float) -> torch.Tensor:
    """Decode int64 [B, 64] search states into fp32 [B, 64, 4] before row scaling."""
    delta, centre, unit = _params(qmode, bits, unit)
    if states.dtype != torch.int64 or states.ndim != 2 or states.shape[1] != 64:
        raise ValueError("expected int64 states [B, 64]")
    q = _lanes(states, qmode)
    if delta:
        q += delta * torch.stack([(states >> (32 + 4 * v)) & 1 for v in range(4)], -1)
    return (q.float() - centre) * unit


def _errors(x, qmode, delta, centre, unit):
    # Round the residual once to match fmaf(-(q - centre), unit, x).
    coarse = torch.arange(15 * qmode + 1, device=x.device)
    levels = (coarse.double() - centre) * unit
    err = (x.double().unsqueeze(-1) - levels).float().square()
    if not delta:
        return err, None
    other = (x.double().unsqueeze(-1) - (levels + delta * unit)).float().square()
    return torch.minimum(err, other), other < err


def _step_cost(state, t, qmode, errors):
    word = _word(state, qmode, K0[t % 4], K1[t % 4]).flatten(1)
    cost = errors[:, t, 0].gather(1, word & 255)
    for lane in range(1, 4):
        cost += errors[:, t, lane].gather(1, (word >> (8 * lane)) & 255)
    return cost.view_as(state)


def _key(cost, shift):
    # Nonnegative fp32 costs sort in bit order. Lower bits break ties.
    return cost.contiguous().view(torch.int32).long() << shift


def _beam(errors, qmode, keep, start, close):
    batch = len(errors)
    device = errors.device
    rows = torch.arange(batch, device=device)
    symbols = torch.arange(256, device=device)
    groups = start.new_zeros(batch, keep)
    groups[:, 0] = start
    costs = errors.new_full((batch, keep), math.inf)
    costs[:, 0] = 0
    history = []

    for t in range(60 if close else 64):
        # Parents sharing the last two bytes compete for the same 256 successors.
        suffix, order = (groups & 0xFFFF).sort(dim=1, stable=True)
        first = torch.ones_like(suffix, dtype=torch.bool)
        first[:, 1:] = suffix[:, 1:] != suffix[:, :-1]
        slot = first.cumsum(1) - 1
        dest = slot.unsqueeze(-1).expand(-1, -1, 256)
        candidate = (groups.gather(1, order).unsqueeze(-1) << 8) | symbols
        total = costs.gather(1, order).unsqueeze(-1) + _step_cost(candidate, t, qmode, errors)
        best = torch.full_like(total, math.inf).scatter_reduce_(1, dest, total, "amin")
        winner = torch.where(total == best.gather(1, dest), order.unsqueeze(-1), keep)
        parents = torch.full_like(winner, keep).scatter_reduce_(1, dest, winner, "amin")
        unique = torch.zeros_like(suffix).scatter_(1, slot, suffix)
        key = _key(best, 24) | (unique.unsqueeze(-1) << 8) | symbols
        top, index = key.flatten(1).topk(keep, largest=False, sorted=True)
        costs = (top >> 24).int().view(torch.float32)
        parent = parents.flatten(1).gather(1, index).clamp_max_(keep - 1)
        history.append((groups, parent, top & 255))
        groups = top & _MASK

    states = start.new_empty(batch, 64)
    if close:
        # Jointly optimize the last free byte and the three forced start bytes.
        state = (groups.unsqueeze(-1) << 8) | symbols
        total = costs.unsqueeze(-1) + _step_cost(state, 60, qmode, errors)
        tail = [state]
        for t, shift in enumerate((16, 8, 0), 61):
            state = ((state & _MASK) << 8) | ((start >> shift) & 255)[:, None, None]
            total += _step_cost(state, t, qmode, errors)
            tail.append(state)
        # Flattening in parent/symbol order gives the desired first-min tie break.
        best, index = total.flatten(1).min(1)
        path = index >> 8
        for t, state in enumerate(tail, 60):
            states[:, t] = state.flatten(1)[rows, index]
    else:
        best = costs[:, 0]
        path = torch.zeros_like(start)
    if not bool(torch.isfinite(best).all()):
        raise RuntimeError("no finite path through split trellis")
    for t in reversed(range(len(history))):
        groups, parent, symbol = history[t]
        byte = symbol[rows, path]
        path = parent[rows, path]
        states[:, t] = (groups[rows, path] << 8) | byte
    return states


def _reference(x, qmode, keep, delta, centre, unit):
    result = []
    for tile in x.split(max(1, (1 << 14) // keep)):
        errors, fine = _errors(tile, qmode, delta, centre, unit)
        # Half-tile rotation preserves the four-phase value function.
        start = torch.zeros(len(tile), dtype=torch.int64, device=x.device)
        first = _beam(errors.roll(32, 1), qmode, keep, start, False)
        states = _beam(errors, qmode, keep, first[:, 32] >> 8, True)
        if fine is not None:
            selected = fine.gather(-1, _lanes(states, qmode).unsqueeze(-1)).squeeze(-1)
            for lane in range(4):
                states |= selected[:, :, lane].long() << (32 + 4 * lane)
        result.append(states)
    return torch.cat(result)


@torch.no_grad()
def encode_tiles(x: torch.Tensor, *, qmode: int, bits: int, keep: int, unit: float,
                 reference: bool = False, cuda_baseline: bool = False) -> torch.Tensor:
    """Encode fp32 [B, 64, 4] targets into tail-biting int64 [B, 64] states.

    CPU inputs and reference=True use Torch. The compiled paths require SM120.
    Set cuda_baseline=True to compare with the baseline CUDA implementation.
    """
    delta, centre, unit = _params(qmode, bits, unit)
    if type(keep) is not int or not 1 <= keep <= 2048:
        raise ValueError("keep must be an integer in 1..2048")
    if x.dtype != torch.float32 or x.ndim != 3 or x.shape[1:] != (64, 4):
        raise ValueError("expected fp32 targets [B, 64, 4]")
    if cuda_baseline and (reference or not x.is_cuda):
        raise ValueError("cuda_baseline requires CUDA input and reference=False")
    if x.device.type not in ("cpu", "cuda"):
        raise ValueError("expected CPU or CUDA input")
    if not len(x):
        return torch.empty(0, 64, dtype=torch.int64, device=x.device)
    if reference or not x.is_cuda:
        if not bool(torch.isfinite(x).all()):
            raise ValueError("non-finite split targets")
        return _reference(x, qmode, keep, delta, centre, unit)
    if torch.cuda.get_device_capability(x.device) != (12, 0):
        raise RuntimeError("compiled split search requires SM120")
    from fitq.convert.enc._split_cuda import load

    fv = torch.tensor(K0 + K1, dtype=torch.int64, device="cpu")
    states, retry = load().encode_tiles(
        x.contiguous(), qmode, bits - 2, 1, delta, keep, fv, centre, unit, not cuda_baseline
    )
    if retry.numel():
        # The bounded CUDA search flags tiles whose exact result it cannot
        # certify. Recompute only those tiles at the original beam width.
        index = retry.long()
        resolved = _reference(x.index_select(0, index), qmode, keep, delta, centre, unit)
        states.index_copy_(0, index, resolved)
    return states
