# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unpacked mixed-length long-context calibration row selection and persistence."""
from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path
from typing import Any, Callable, Sequence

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
    exclude_rows: Sequence[Sequence[int]] | None = None,
) -> tuple[list[list[int]], list[int], list[str], list[str | None]]:
    """Select up to ``long_rows`` unbroken single-document rows longer than ``min_seq_len`` up to ``long_seq_len``.

    Prefers ``long_context`` documents stratified round-robin across ``sub_domains`` with fair water-filling
    redistribution when some subdomains run dry. Avoids duplicating prefixes already sampled in ``exclude_rows``
    (base ``2K`` rows) by prioritizing unseen documents and disjoint offset windows (``w0 >= min_seq_len``),
    falling back to tail-shifted windows and right-padded shorter rows only if needed.
    """
    want = int(long_rows)
    l_seq = int(long_seq_len)
    m_seq = int(min_seq_len)
    if want <= 0 or l_seq <= m_seq:
        return [], [], [], []
    rng = random.Random(int(seed) + 1009)
    cat_order = (["long_context"] if "long_context" in by_cat else []) + [
        c for c in sorted(by_cat) if c != "long_context"
    ]
    dedup_len = max(1, min(64, m_seq))
    base_prefixes: set[tuple[int, ...]] = set()
    if exclude_rows is not None:
        for row in exclude_rows:
            if len(row) >= dedup_len:
                base_prefixes.add(tuple(int(t) for t in row[:dedup_len]))

    LongRec = tuple[list[int], int, str, str | None]
    selected: list[LongRec] = []
    seen_prefix: set[tuple[int, ...]] = set()

    for cat in cat_order:
        if len(selected) >= want:
            break
        remaining = want - len(selected)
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

        full_disjoint_by_sd: dict[str, list[LongRec]] = {k: [] for k in sd_keys}
        full_offset_by_sd: dict[str, list[LongRec]] = {k: [] for k in sd_keys}
        short_disjoint_by_sd: dict[str, list[LongRec]] = {k: [] for k in sd_keys}
        short_overlap_by_sd: dict[str, list[LongRec]] = {k: [] for k in sd_keys}
        sd_pos: dict[str, int] = {k: 0 for k in sd_keys}
        sd_buf: dict[str, list[tuple[int, str, list[int]]]] = {k: [] for k in sd_keys}
        step = max(1, int(batch_size))

        def _classify_doc(k: str, doc_idx: int, txt: str, ids: list[int]) -> None:
            n_tok = len(ids)
            if n_tok <= m_seq:
                return
            cdoc = docs[doc_idx] if doc_idx < len(docs) else None
            is_chat = cdoc is not None and cdoc.messages is not None
            sd_val = sds[doc_idx] if doc_idx < len(sds) else (k or None)
            if n_tok >= l_seq:
                if is_chat:
                    dmask = doc_kl_mask(cdoc, txt, ids, tok)
                    w0 = select_chat_window_start(dmask, l_seq, doc_ids=ids, tok=tok)
                else:
                    w0 = 0
                pref0 = tuple(ids[w0 : w0 + dedup_len])
                if pref0 not in seen_prefix and pref0 not in base_prefixes:
                    seen_prefix.add(pref0)
                    full_disjoint_by_sd[k].append((ids[w0 : w0 + l_seq], l_seq, cat, sd_val))
                    return
                if pref0 in base_prefixes:
                    # Prefer a completely disjoint full window starting at/after min_seq_len
                    w_off = max(m_seq, w0 + m_seq)
                    while w_off + l_seq <= n_tok:
                        pref_off = tuple(ids[w_off : w_off + dedup_len])
                        if pref_off not in seen_prefix and pref_off not in base_prefixes:
                            seen_prefix.add(pref_off)
                            full_disjoint_by_sd[k].append((ids[w_off : w_off + l_seq], l_seq, cat, sd_val))
                            return
                        w_off += m_seq
                    # Otherwise shift to tail offset (distinct prefix, lower priority than fully disjoint docs)
                    w_tail = n_tok - l_seq
                    if w_tail > 0:
                        pref_tail = tuple(ids[w_tail : w_tail + dedup_len])
                        if pref_tail not in seen_prefix and pref_tail not in base_prefixes:
                            seen_prefix.add(pref_tail)
                            full_offset_by_sd[k].append((ids[w_tail : w_tail + l_seq], l_seq, cat, sd_val))
                return
            # Right-padded medium document (min_seq_len < n_tok < long_seq_len)
            pref_s = tuple(ids[:dedup_len])
            if pref_s not in seen_prefix and pref_s not in base_prefixes:
                seen_prefix.add(pref_s)
                short_disjoint_by_sd[k].append((ids + [pad_id] * (l_seq - n_tok), n_tok, cat, sd_val))
                return
            if pref_s in base_prefixes:
                if n_tok - m_seq > m_seq:
                    suf = ids[m_seq:]
                    pref_suf = tuple(suf[:dedup_len])
                    if pref_suf not in seen_prefix and pref_suf not in base_prefixes:
                        seen_prefix.add(pref_suf)
                        short_disjoint_by_sd[k].append((suf + [pad_id] * (l_seq - len(suf)), len(suf), cat, sd_val))
                        return
                if pref_s not in seen_prefix:
                    seen_prefix.add(pref_s)
                    short_overlap_by_sd[k].append((ids + [pad_id] * (l_seq - n_tok), n_tok, cat, sd_val))

        def _sd_full_count(k: str) -> int:
            return len(full_disjoint_by_sd[k]) + len(full_offset_by_sd[k])

        # Water-filling scan across subdomains so unfilled quotas redistribute fairly without re-encoding
        while sum(_sd_full_count(k) for k in sd_keys) < remaining:
            active = [k for k in sd_keys if sd_buf[k] or sd_pos[k] < len(sd_groups[k])]
            if not active:
                break
            deficit = remaining - sum(_sd_full_count(k) for k in sd_keys)
            bump = max(1, int(math.ceil(deficit / float(len(active)))))
            for k in active:
                target_k = _sd_full_count(k) + bump
                idxs = sd_groups[k]
                while _sd_full_count(k) < target_k:
                    if not sd_buf[k]:
                        if sd_pos[k] >= len(idxs):
                            break
                        b_idxs = idxs[sd_pos[k] : sd_pos[k] + step]
                        sd_pos[k] += len(b_idxs)
                        b_texts = [texts[i] for i in b_idxs]
                        sd_buf[k] = list(zip(b_idxs, b_texts, encode_batch(tok, b_texts)))
                    while sd_buf[k] and _sd_full_count(k) < target_k:
                        doc_idx, txt, ids = sd_buf[k].pop(0)
                        _classify_doc(k, doc_idx, txt, ids)

        # Within each subdomain, prioritize completely disjoint windows before tail-offset windows
        full_by_sd = {k: full_disjoint_by_sd[k] + full_offset_by_sd[k] for k in sd_keys}
        short_by_sd = {k: short_disjoint_by_sd[k] + short_overlap_by_sd[k] for k in sd_keys}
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
