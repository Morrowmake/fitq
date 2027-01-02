# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Validation helpers for routed experts of different intermediate widths (FORMAT.md section 1.4)."""
from __future__ import annotations

import re

from fitq.format.header import HxFormatError, MATRIX_KINDS, Names, _int

RAGGED_FEATURE = "ragged_expert_intermediate"
RAGGED_BLOCK = 128
EXPERT_RECORD_SETS = frozenset({
    frozenset({"gate_up", "down"}),
    frozenset({"gate", "up", "down"}),
    frozenset({"up", "down"}),
})


def expert_records(tensors: dict, names: Names) -> dict[str, dict[int, dict[str, str]]]:
    """``{layer key: {expert: {projection: record name}}}`` of the routed-expert matrices. The layer key is that of
    the ragged summary: ``"<l>"`` for a decoder layer, ``"mtp.<i>"`` for a drafting layer."""
    out: dict[str, dict[int, dict[str, str]]] = {}
    for name, e in tensors.items():
        if not isinstance(e, dict) or e.get("kind") not in MATRIX_KINDS:
            continue
        m = names.expert_re.match(name)
        g = m or names.mtp_expert_re.match(name)
        if g is None:
            continue
        key = f"{'' if m else 'mtp.'}{int(g.group(1))}"
        e_idx = int(g.group(2))
        proj = names.canon_expert_proj(g.group(3))
        slot = out.setdefault(key, {}).setdefault(e_idx, {})
        if proj in slot:
            raise HxFormatError(
                f"{name} and {slot[proj]} both map to expert {e_idx}.{proj} in layer {key}"
            )
        slot[proj] = name
    return out


def _check_expert_record_sets(tensors: dict, what: str, names: Names) -> None:
    """Every MoE layer's routed experts must be 0..E-1 with one consistent valid projection set."""
    for key, ex in sorted(expert_records(tensors, names).items()):
        sets = {frozenset(pr) for pr in ex.values()}
        if sorted(ex) != list(range(len(ex))) or len(sets) != 1 or not sets <= EXPERT_RECORD_SETS:
            raise HxFormatError(
                f"{what}: layer {key}: experts must be 0..E-1, each with gate_up (or gate+up, or up) and down"
            )


def _matrix_shape(tensors: dict, name: str) -> tuple[int, int]:
    shape = tensors[name].get("shape")
    if not (isinstance(shape, (list, tuple)) and len(shape) == 2 and all(_int(x) and x > 0 for x in shape)):
        raise HxFormatError(f"{name}: shape {shape!r} is not [N, K] with N, K positive")
    return int(shape[0]), int(shape[1])


def _ragged_summary(meta: dict, what: str) -> dict:
    """The ``layers`` of a well-formed ``meta.ragged_expert_intermediate``; ``{}`` when neither the feature nor the
    summary is there."""
    F, B = RAGGED_FEATURE, RAGGED_BLOCK
    flagged = F in (meta.get("required_features") or [])
    if flagged != (F in meta):
        raise HxFormatError(
            f"{what}: meta.required_features lists {F!r} but meta.{F} is missing" if flagged
            else f"{what}: meta.{F} is present but meta.required_features does not list {F!r}"
        )
    if not flagged:
        return {}
    s = meta[F]
    if not (isinstance(s, dict) and set(s) == {"align_blocks", "block", "layers"}):
        raise HxFormatError(f"{what}: meta.{F} must be an object with exactly align_blocks, block and layers")
    for k, v in (("block", B), ("align_blocks", 1)):
        if not (_int(s[k]) and s[k] == v):
            raise HxFormatError(f"{what}: meta.{F}.{k} must be {v}, got {s[k]!r}")
    a8 = meta.get("a8_block_size")
    if a8 is not None and not (_int(a8) and a8 == B):
        raise HxFormatError(f"{what}: meta.{F} needs meta.a8_block_size {B} (or null), got {a8!r}")
    if not (isinstance(s["layers"], dict) and s["layers"]):
        raise HxFormatError(f"{what}: meta.{F}.layers must be a non-empty object")
    for key, lay in s["layers"].items():
        w = f"{what}: meta.{F}.layers[{key!r}]"
        if not isinstance(key, str) or not re.fullmatch(r"(?:mtp\.)?(?:0|[1-9][0-9]*)", key):
            raise HxFormatError(f"{w}: the key must be '<l>' or 'mtp.<i>' in decimal without padding")
        if not (isinstance(lay, dict) and set(lay) == {"blocks", "full_blocks"} and isinstance(lay["blocks"], list)):
            raise HxFormatError(f"{w}: must be an object with exactly blocks (a list) and full_blocks")
        full = lay["full_blocks"]
        if not (_int(full) and full >= 1):
            raise HxFormatError(f"{w}: full_blocks must be an integer >= 1, got {full!r}")
        for e, n in enumerate(lay["blocks"]):
            if not (_int(n) and 1 <= n <= full):
                raise HxFormatError(f"{w}: blocks[{e}] = {n!r} is not an integer in 1..{full} (full_blocks)")
        if all(n == full for n in lay["blocks"]):
            raise HxFormatError(f"{w}: no expert is narrower than full_blocks {full}; the layer must not be listed")
    return s["layers"]


def check_ragged_experts(
    meta: dict, tensors: dict, what: str, names: Names | None = None, *, config_width: int | None = None,
) -> dict:
    """Validate ``meta.ragged_expert_intermediate`` against the routed-expert records (FORMAT.md section 1.4) and
    return its ``layers`` (``{}`` without the feature).

    ``config_width``: the routed-expert width of the model config, when the caller knows it. Every listed layer's
    ``full_blocks`` and every expert of an unlisted layer must then agree with it. Without it nothing in the
    manifest tells the full width of an unlisted layer.
    """
    F, B = RAGGED_FEATURE, RAGGED_BLOCK
    listed = _ragged_summary(meta, what)
    recs = expert_records(tensors, Names.of_meta(meta) if names is None else names)
    for key, lay in listed.items():
        ex, blocks = recs.get(key, {}), lay["blocks"]
        if sorted(ex) != list(range(len(blocks))):
            raise HxFormatError(
                f"{what}: meta.{F}.layers[{key!r}]: blocks has {len(blocks)} entries, the layer's records hold "
                f"{len(ex)} experts; need one entry per expert 0..E-1"
            )
        if config_width not in (None, B * lay["full_blocks"]):
            raise HxFormatError(
                f"{what}: meta.{F}.layers[{key!r}]: full_blocks {lay['full_blocks']} is {B * lay['full_blocks']} "
                f"neurons, the model config has {config_width}"
            )
    for key, ex in recs.items():
        where = f"{what}: layer {key}"
        blocks = listed[key]["blocks"] if key in listed else None
        width = {e: _matrix_shape(tensors, pr["down"])[1] for e, pr in sorted(ex.items()) if "down" in pr}
        if blocks is None:
            lo, hi = min(width.values(), default=0), max(width.values(), default=0)
            if lo != hi and (listed or all(v % B == 0 for v in width.values())):
                raise HxFormatError(
                    f"{where}: its experts have between {lo} and {hi} intermediate neurons, which needs the {F} "
                    f"feature and an entry for the layer in meta.{F}"
                )
            if config_width is not None and width and (lo, hi) != (config_width, config_width):
                raise HxFormatError(
                    f"{where}: its experts have {lo if lo != config_width else hi} intermediate neurons, the model "
                    f"config has {config_width}, but meta.{F} does not list the layer"
                )
        else:
            for e, n in enumerate(blocks):
                _check_listed_expert(tensors, ex[e], width.get(e), B * n, f"{where} expert {e}")
        if not listed and config_width is None:
            continue
        halves = set()   # rows per neuron of the fused records: 2 (gate, up) or 1 (ungated), the same in a layer
        for e, w in width.items():
            for p in sorted(set(ex[e]) - {"down"}):
                rows = _matrix_shape(tensors, ex[e][p])[0]
                h = 2 if p == "gate_up" and rows == 2 * w else 1
                if p == "gate_up":
                    halves.add(h)
                if rows != h * w or len(halves) > 1:
                    raise HxFormatError(
                        f"{where} expert {e}: {ex[e][p]} has {rows} rows for {w} neurons (one row per neuron, or "
                        f"two in every fused gate_up of the layer)"
                    )
    return listed


def _check_listed_expert(tensors: dict, pr: dict, width: int | None, want: int, where: str) -> None:
    """One expert of a listed layer: ``want`` columns of ``down`` and 128-wide rotations on the intermediate side.
    (That ``down``'s sign record has its width and block is checked for every matrix.)"""
    if width is None or len(pr) < 2:
        raise HxFormatError(f"{where}: needs a down record and a gate_up, gate or up record")
    if frozenset(pr) not in EXPERT_RECORD_SETS:
        raise HxFormatError(f"{where}: invalid expert projection set {sorted(pr)}")
    if width != want:
        raise HxFormatError(f"{where}: {pr['down']} has {width} columns, meta.{RAGGED_FEATURE} says {want}")
    for p, name in sorted(pr.items()):
        side = "rot_in" if p == "down" else "rot_out"
        if tensors[name].get(side) != RAGGED_BLOCK:
            raise HxFormatError(f"{where}: {name} needs {side} {RAGGED_BLOCK}, has {tensors[name].get(side)!r}")
