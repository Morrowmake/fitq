# SPDX-License-Identifier: Apache-2.0
"""Batch causal prefixes within an existing shard or checkpoint boundary."""
from __future__ import annotations

import os

import torch

from fitq.convert.runtime.streamio import compute_valid_seq_lens


def trim_enabled() -> bool:
    return os.environ.get("FITQ_TRIM_PAD", "1").strip().lower() not in ("0", "off", "no", "false")


def length_order(mask: torch.Tensor | None, bs: int, spans) -> list[int] | None:
    """Physical-to-logical row map. Preserve ties and skip spans without aligned token savings."""
    if mask is None or bs <= 1 or not trim_enabled():
        return None
    n, s = mask.shape
    raw = compute_valid_seq_lens(mask, s)
    if raw is None:
        return None
    widths = [min(s, max(1, -(-v // 64)) * 64) for v in raw]

    def slots(rows):
        batches = (rows[i:i + bs] for i in range(0, len(rows), bs))
        return sum(len(batch) * max(widths[j] for j in batch) for batch in batches)

    order = list(range(n))
    for start, end in spans:
        rows = order[start:end]
        grouped = sorted(rows, key=widths.__getitem__, reverse=True)
        if slots(grouped) < slots(rows):
            order[start:end] = grouped
    return order if order != list(range(n)) else None


def capture_base(ids, mask, args, sig_inputs, rec_inputs):
    """Base and compressed streams share one layout. Keep capped expert samples in source order."""
    from fitq.convert.runtime.capshard import slices

    # An all-empty batch has zero-width stream input but the layer expects at least one tile.
    if getattr(args, "ad_cap", 0) or mask is None or not mask.any(dim=1).all():
        return ids, mask
    spans = slices(len(ids), args.calib_bs, max(1, args.capture_shards))
    order = length_order(mask, args.calib_bs, spans)
    if order is None:
        return ids, mask
    sig_inputs["base_row_order"] = rec_inputs["base_row_order"] = order
    return ids[order], mask[order]
