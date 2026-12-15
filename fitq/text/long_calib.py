# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unpacked mixed-length long-context calibration row selection and persistence."""
from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path
from typing import Any, Callable

from fitq.convert.runtime.atomic import atomic_torch_save
from fitq.text.kl_mask import select_chat_window_start

DEFAULT_LONG_CALIB_ROWS = 16
DEFAULT_LONG_CALIB_SEQ_LEN = 8192


def validate_long_calib_args(long_rows: int, long_seq_len: int, seq_len: int, error_cls: type[Exception]) -> tuple[int, int]:
    """Validate and resolve ``(want_long_rows, eff_long_seq_len)`` (disabling when ``long_seq_len <= seq_len``)."""
    want = int(long_rows)
    eff_s = int(long_seq_len)
    if want < 0:
        raise error_cls(f"long_rows ({long_rows}) must be >= 0")
    if want > 0 and eff_s < 16:
        raise error_cls(f"long_seq_len ({long_seq_len}) must be >= 16 when long_rows > 0")
    if eff_s <= int(seq_len):
        want = 0
    return want, eff_s


def select_long_context_rows(
    by_cat: dict[str, list[str]],
    by_cat_docs: dict[str, list[Any]],
    by_cat_sub_domains: dict[str, list[str | None]],
    tok: Any,
    *,
    long_rows: int,
    long_seq_len: int,
    min_seq_len: int,
    seed: int,
    pad_id: int,
    encode_batch: Callable[[Any, list[str]], list[list[int]]],
    doc_kl_mask: Callable[[Any, str, list[int], Any], list[bool]],
    batch_size: int = 32,
) -> tuple[list[list[int]], list[int], list[str], list[str | None]]:
    """Select up to ``long_rows`` unbroken single-document rows longer than ``min_seq_len`` up to ``long_seq_len``.

    Prefers ``long_context`` documents stratified round-robin across ``sub_domains`` (full ``>= long_seq_len`` rows
    first, then right-padded ``min_seq_len < len < long_seq_len`` rows; 0 cross-document stitching). Falls back to
    other categories only if ``long_context`` has fewer than ``long_rows`` qualifying documents.
    """
    want = int(long_rows)
    if want <= 0 or int(long_seq_len) <= int(min_seq_len):
        return [], [], [], []
    rng = random.Random(int(seed) + 1009)
    cat_order = (["long_context"] if "long_context" in by_cat else []) + [
        c for c in sorted(by_cat) if c != "long_context"
    ]
    LongRec = tuple[list[int], int, str, str | None]
    selected: list[LongRec] = []
    seen_prefix: set[tuple[int, ...]] = set()

    for cat in cat_order:
        if len(selected) >= want:
            break
        texts = by_cat[cat]
        docs = by_cat_docs[cat]
        sds = by_cat_sub_domains[cat]
        sd_groups: dict[str, list[int]] = {}
        for idx, sd in enumerate(sds):
            key = sd if (isinstance(sd, str) and sd) else ""
            sd_groups.setdefault(key, []).append(idx)
        sd_keys = sorted(sd_groups)
        for k in sd_keys:
            rng.shuffle(sd_groups[k])

        per_sd_target = max(1, int(math.ceil((want - len(selected)) / float(max(1, len(sd_keys))))))
        full_by_sd: dict[str, list[LongRec]] = {k: [] for k in sd_keys}
        short_by_sd: dict[str, list[LongRec]] = {k: [] for k in sd_keys}
        step = max(1, int(batch_size))
        for k in sd_keys:
            idxs = sd_groups[k]
            for off in range(0, len(idxs), step):
                b_idxs = idxs[off : off + step]
                b_texts = [texts[i] for i in b_idxs]
                for doc_idx, txt, ids in zip(b_idxs, b_texts, encode_batch(tok, b_texts)):
                    n_tok = len(ids)
                    if n_tok <= int(min_seq_len):
                        continue
                    cdoc = docs[doc_idx] if doc_idx < len(docs) else None
                    is_chat = cdoc is not None and cdoc.messages is not None
                    sd_val = sds[doc_idx] if doc_idx < len(sds) else (k or None)
                    if n_tok >= int(long_seq_len):
                        if is_chat:
                            dmask = doc_kl_mask(cdoc, txt, ids, tok)
                            w0 = select_chat_window_start(dmask, int(long_seq_len), doc_ids=ids, tok=tok)
                        else:
                            w0 = 0
                        row_ids = ids[w0 : w0 + int(long_seq_len)]
                        key_dedup = tuple(row_ids[:64])
                        if key_dedup in seen_prefix:
                            continue
                        seen_prefix.add(key_dedup)
                        full_by_sd[k].append((row_ids, int(long_seq_len), cat, sd_val))
                        if len(full_by_sd[k]) >= per_sd_target and len(sd_keys) > 1:
                            break
                    else:
                        row_ids = ids + [pad_id] * (int(long_seq_len) - n_tok)
                        key_dedup = tuple(ids[:64])
                        if key_dedup in seen_prefix:
                            continue
                        seen_prefix.add(key_dedup)
                        short_by_sd[k].append((row_ids, n_tok, cat, sd_val))
                if len(full_by_sd[k]) >= per_sd_target and len(sd_keys) > 1:
                    break

        sd_rr = list(sd_keys)
        rng.shuffle(sd_rr)
        for bucket in (full_by_sd, short_by_sd):
            pos = 0
            while len(selected) < want:
                progressed = False
                for k in sd_rr:
                    if pos < len(bucket[k]):
                        selected.append(bucket[k][pos])
                        progressed = True
                        if len(selected) >= want:
                            break
                if not progressed:
                    break
                pos += 1

    return (
        [r for r, _, _, _ in selected],
        [rl for _, rl, _, _ in selected],
        [c for _, _, c, _ in selected],
        [sd for _, _, _, sd in selected],
    )


def write_long_calib_files(
    out_path: Path,
    *,
    long_rows_ids: list[list[int]],
    long_row_lens: list[int],
    long_row_cats: list[str],
    long_row_sds: list[str | None],
    long_seq_len: int,
    files_rec: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    """Atomically write ``tokens_long.pt`` + ``valid_mask_long.pt`` (or unlink stale files when empty)."""
    long_tok_path = out_path / "tokens_long.pt"
    long_vm_path = out_path / "valid_mask_long.pt"
    if not long_rows_ids:
        long_tok_path.unlink(missing_ok=True)
        long_vm_path.unlink(missing_ok=True)
        return
    import torch

    long_tensor = torch.tensor(long_rows_ids, dtype=torch.int64).contiguous()
    lrl_t = torch.tensor(long_row_lens, dtype=torch.int64).unsqueeze(1)
    long_vm_tensor = (torch.arange(int(long_seq_len), dtype=torch.int64).unsqueeze(0) < lrl_t).contiguous()
    long_ids_sha = hashlib.sha256(long_tensor.numpy().tobytes()).hexdigest()
    long_vm_sha = hashlib.sha256(long_vm_tensor.numpy().tobytes()).hexdigest()
    atomic_torch_save(long_tensor, long_tok_path)
    atomic_torch_save(long_vm_tensor, long_vm_path)
    files_rec["tokens_long.pt"] = {
        "rows": int(long_tensor.shape[0]),
        "seq_len": int(long_seq_len),
        "ids_sha256": long_ids_sha,
    }
    files_rec["valid_mask_long.pt"] = {
        "rows": int(long_vm_tensor.shape[0]),
        "seq_len": int(long_seq_len),
        "mask_sha256": long_vm_sha,
    }
    manifest["long_rows"] = len(long_rows_ids)
    manifest["long_seq_len"] = int(long_seq_len)
    manifest["long_row_lengths"] = list(long_row_lens)
    manifest["long_active_tokens"] = int(sum(long_row_lens))
    manifest["long_row_categories"] = list(long_row_cats)
    if any(sd is not None for sd in long_row_sds):
        manifest["long_row_sub_domains"] = list(long_row_sds)
