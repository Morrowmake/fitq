# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Row shards of one sensitivity run on several machines: rows per shard, memory split, and the checks before a merge."""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct
import sys
from typing import Any

import torch

from fitq.budget.fisher_math import FisherSensitivityError

_SAMPLES_PER_FILE = 16
_SAMPLE_BYTES = 64 << 10


def shard_whole_batch_positions(
    total_rows: int, sh_idx: int, sh_num: int, batch_block: int
) -> list[int]:
    """Assign rows to shard ``sh_idx / sh_num`` in contiguous whole micro-batch blocks.

    Keeping micro-batches intact guarantees identical sibling rows, padding lengths,
    and ``F.grouped_mm`` shapes across 1, 2, 4, and 8 GPUs while remaining domain- and
    length-balanced over the stratified input order.
    """
    if sh_num <= 1:
        return list(range(total_rows))
    blk = max(1, int(batch_block))
    if total_rows >= sh_num * blk:
        blocks = [list(range(b0, min(total_rows, b0 + blk))) for b0 in range(0, total_rows, blk)]
        return [r for block in blocks[sh_idx::sh_num] for r in block]
    return list(range(sh_idx, total_rows, sh_num))


def shard_lengths(total_rows: int, sh_num: int, batch_block: int) -> list[int]:
    """The different row counts among the shards of a run, without 0."""
    lens = {len(shard_whole_batch_positions(total_rows, k, sh_num, batch_block)) for k in range(sh_num)}
    return sorted(lens - {0})


def resolve_shards_here(shards_here: int | None, sh_num: int) -> int:
    """Shards that share this machine's memory: all of them unless ``--shards-here`` says otherwise."""
    if shards_here is None:
        return int(sh_num)
    if not 1 <= int(shards_here) <= int(sh_num):
        raise FisherSensitivityError(f"--shards-here must be between 1 and the {sh_num} shards of --shard, got {shards_here}")
    return int(shards_here)


def model_content_id(model_path: Path | str) -> str:
    """sha256 over config.json and, per weight file, its name, size, header and 16 samples of 64 KiB; never the location.

    The samples tell a fine-tune from its base model, whose headers are equal. This is not a checksum of all weights:
    a change outside the samples stays unnoticed.
    """
    from fitq.convert.ckpt import Checkpoint

    ck = Checkpoint(model_path)
    h = hashlib.sha256((ck.path / "config.json").read_bytes())
    for fn in ck.files():
        with open(ck.path / fn, "rb") as fh:
            size = fh.seek(0, 2)
            fh.seek(0)
            head = fh.read(8)
            head += fh.read(struct.unpack("<Q", head)[0])
            h.update(f"{fn}:{size}:".encode())
            h.update(head)
            span = max(0, size - len(head) - _SAMPLE_BYTES)
            for i in range(_SAMPLES_PER_FILE):
                fh.seek(len(head) + span * i // (_SAMPLES_PER_FILE - 1))
                h.update(fh.read(_SAMPLE_BYTES))
    return h.hexdigest()


def run_identity(
    model_path: Path | str, ids: torch.Tensor, *masks: torch.Tensor | None, shards_here: int
) -> dict[str, Any]:
    """What a shard file says about its run: the contents of the model and of all token rows and masks, not their paths."""
    h = hashlib.sha256()
    for t in (ids, *masks):
        h.update(b"none" if t is None else f"{tuple(t.shape)}:{t.dtype}:".encode())
        if t is not None:
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return {"shards_here": int(shards_here), "model_sha256": model_content_id(model_path), "text_sha256": h.hexdigest()}


def model_key(docs: list[dict[str, Any]]) -> tuple[str, ...]:
    """The path identifies the model only where a shard has no content id (written by an older version)."""
    return () if all(d.get("model_sha256") for d in docs) else ("model",)


def check_same_run(
    docs: list[dict[str, Any]], *, what: str, content: tuple[str, ...], sizes: tuple[str, ...]
) -> None:
    """Refuse shards of different inputs, and shards of a run on several machines whose batch sizes differ.

    ``content`` keys are compared where both shards carry them. Shards that all ran on one machine
    (``shards_here == num_shards``) merge as before: differing ``sizes`` only print a warning there.
    """
    ref = docs[0]
    split = any(int(d.get("shards_here") or d["num_shards"]) < int(d["num_shards"]) for d in docs)
    for d in docs[1:]:
        for k in content:
            if d.get(k) is not None and ref.get(k) is not None and d[k] != ref[k]:
                raise FisherSensitivityError(f"{what}: shard {d.get('shard')} mismatch on {k!r}")
    # A shard without rows ran no batches.
    ran = [d for d in docs if d.get("rows") != 0]
    for d in ran:
        for k in sizes:
            if split and d.get(k) is None:
                raise FisherSensitivityError(f"{what}: shard {d.get('shard')} has no {k!r}, required for shards of several machines")
            if d.get(k) == ran[0].get(k):
                continue
            msg = (
                f"{what}: shard {d.get('shard')} mismatch on {k!r}: {d.get(k)} instead of {ran[0].get(k)}; batch sizes "
                "change the numbers"
            )
            if split:
                raise FisherSensitivityError(
                    f"{msg}. Fix them on every machine with FITQ_FISHER_BWD_BS, FITQ_FISHER_FWD_BS, FITQ_QBG_STREAM_BATCH "
                    "and --max-host-ram, and repeat this shard"
                )
            print(
                f"[fitq] warning: {msg}. If the shards ran on several machines, start them with --shards-here",
                file=sys.stderr, flush=True,
            )
