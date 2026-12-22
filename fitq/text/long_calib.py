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

    When a dedicated ``long_context`` category exists (v4 schema), prefers it first stratified round-robin
    across ``sub_domains`` with fair water-filling redistribution. When ``long_context`` is absent (v5 schema,
    where long documents are scattered across all domains), stratifies round-robin across ALL domains and their
    sub-domains simultaneously rather than greedily draining the first alphabetical domain. Avoids duplicating
    prefixes already sampled in ``exclude_rows`` (base ``2K`` rows) by prioritizing unseen documents and
    disjoint offset windows (``w0 >= min_seq_len``), falling back to tail-shifted windows and right-padded
    shorter rows only if needed.
    """
    want = int(long_rows)
    l_seq = int(long_seq_len)
    m_seq = int(min_seq_len)
    if want <= 0 or l_seq <= m_seq:
        return [], [], [], []
    rng = random.Random(int(seed) + 1009)
    has_dedicated_long = "long_context" in by_cat
    # Phase 1 (if dedicated long_context exists): sample from ["long_context"]; then fallback pool of all other domains.
    # When no dedicated long_context exists (v5 scattered long docs): sample all domains jointly in one round-robin pass.
    other_cats = [c for c in sorted(by_cat) if c != "long_context"]
    cat_phases: list[list[str]] = (
        [["long_context"], other_cats] if has_dedicated_long else [other_cats]
    )
    dedup_len = max(1, min(64, m_seq))
    base_prefixes: set[tuple[int, ...]] = set()
    if exclude_rows is not None:
        for row in exclude_rows:
            if len(row) >= dedup_len:
                base_prefixes.add(tuple(int(t) for t in row[:dedup_len]))

    LongRec = tuple[list[int], int, str, str | None]
    selected: list[LongRec] = []
    seen_prefix: set[tuple[int, ...]] = set()

    for phase_cats in cat_phases:
        if len(selected) >= want or not phase_cats:
            break
        remaining = want - len(selected)
        # Group indices by (cat, sub_domain) so multi-domain phases round-robin fairly across domains first,
        # and across sub-domains within each domain.
        cat_sd_groups: dict[str, dict[str, list[int]]] = {}
        for cat in phase_cats:
            sds = by_cat_sub_domains[cat]
            sd_map: dict[str, list[int]] = {}
            for idx, sd in enumerate(sds):
                key = sd if (isinstance(sd, str) and sd) else ""
                sd_map.setdefault(key, []).append(idx)
            for k in sorted(sd_map):
                rng.shuffle(sd_map[k])
            if sd_map:
                cat_sd_groups[cat] = sd_map
        active_cats = sorted(cat_sd_groups)
        if not active_cats:
            continue

        # Flat keys (cat, sd_key) for batched scanning, while preserving per-domain fairness
        pair_keys = [(c, k) for c in active_cats for k in sorted(cat_sd_groups[c])]
        full_disjoint_by_pk: dict[tuple[str, str], list[LongRec]] = {pk: [] for pk in pair_keys}
        full_offset_by_pk: dict[tuple[str, str], list[LongRec]] = {pk: [] for pk in pair_keys}
        short_disjoint_by_pk: dict[tuple[str, str], list[LongRec]] = {pk: [] for pk in pair_keys}
        short_overlap_by_pk: dict[tuple[str, str], list[LongRec]] = {pk: [] for pk in pair_keys}
        pk_pos: dict[tuple[str, str], int] = {pk: 0 for pk in pair_keys}
        pk_buf: dict[tuple[str, str], list[tuple[int, str, list[int]]]] = {pk: [] for pk in pair_keys}
        step = max(1, int(batch_size))

        def _classify_doc(pk: tuple[str, str], doc_idx: int, txt: str, ids: list[int]) -> None:
            cat, k = pk
            n_tok = len(ids)
            if n_tok <= m_seq:
                return
            docs = by_cat_docs[cat]
            sds = by_cat_sub_domains[cat]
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
                    full_disjoint_by_pk[pk].append((ids[w0 : w0 + l_seq], l_seq, cat, sd_val))
                    return
                if pref0 in base_prefixes:
                    w_off = max(m_seq, w0 + m_seq)
                    while w_off + l_seq <= n_tok:
                        pref_off = tuple(ids[w_off : w_off + dedup_len])
                        if pref_off not in seen_prefix and pref_off not in base_prefixes:
                            seen_prefix.add(pref_off)
                            full_disjoint_by_pk[pk].append((ids[w_off : w_off + l_seq], l_seq, cat, sd_val))
                            return
                        w_off += m_seq
                    w_tail = n_tok - l_seq
                    if w_tail > 0:
                        pref_tail = tuple(ids[w_tail : w_tail + dedup_len])
                        if pref_tail not in seen_prefix and pref_tail not in base_prefixes:
                            seen_prefix.add(pref_tail)
                            full_offset_by_pk[pk].append((ids[w_tail : w_tail + l_seq], l_seq, cat, sd_val))
                return
            pref_s = tuple(ids[:dedup_len])
            if pref_s not in seen_prefix and pref_s not in base_prefixes:
                seen_prefix.add(pref_s)
                if len(short_disjoint_by_pk[pk]) < remaining:
                    short_disjoint_by_pk[pk].append((ids, n_tok, cat, sd_val))
                return
            if pref_s in base_prefixes:
                if n_tok - m_seq > m_seq:
                    suf = ids[m_seq:]
                    pref_suf = tuple(suf[:dedup_len])
                    if pref_suf not in seen_prefix and pref_suf not in base_prefixes:
                        seen_prefix.add(pref_suf)
                        if len(short_disjoint_by_pk[pk]) < remaining:
                            short_disjoint_by_pk[pk].append((suf, len(suf), cat, sd_val))
                        return
                if pref_s not in seen_prefix:
                    seen_prefix.add(pref_s)
                    if len(short_overlap_by_pk[pk]) < remaining:
                        short_overlap_by_pk[pk].append((ids, n_tok, cat, sd_val))

        def _pk_full_count(pk: tuple[str, str]) -> int:
            return len(full_disjoint_by_pk[pk]) + len(full_offset_by_pk[pk])

        def _pk_has_more(pk: tuple[str, str]) -> bool:
            c, k = pk
            return bool(pk_buf[pk]) or pk_pos[pk] < len(cat_sd_groups[c][k])

        def _scan_pk_until(pk: tuple[str, str], target_full: int) -> None:
            c, k = pk
            texts = by_cat[c]
            idxs = cat_sd_groups[c][k]
            while _pk_full_count(pk) < target_full:
                if not pk_buf[pk]:
                    if pk_pos[pk] >= len(idxs):
                        break
                    b_idxs = idxs[pk_pos[pk] : pk_pos[pk] + step]
                    pk_pos[pk] += len(b_idxs)
                    b_texts = [texts[i] for i in b_idxs]
                    pk_buf[pk] = list(zip(b_idxs, b_texts, encode_batch(tok, b_texts)))
                while pk_buf[pk] and _pk_full_count(pk) < target_full:
                    doc_idx, txt, ids = pk_buf[pk].pop(0)
                    _classify_doc(pk, doc_idx, txt, ids)

        # Fair domain-first water-filling scan: give every active domain equal opportunity before spilling over
        cat_rr = list(active_cats)
        rng.shuffle(cat_rr)
        sd_rr_by_cat = {}
        for c in cat_rr:
            sk = sorted(cat_sd_groups[c])
            rng.shuffle(sk)
            sd_rr_by_cat[c] = sk

        while sum(_pk_full_count(pk) for pk in pair_keys) < remaining:
            live_cats = [c for c in cat_rr if any(_pk_has_more((c, k)) for k in sd_rr_by_cat[c])]
            if not live_cats:
                break
            deficit = remaining - sum(_pk_full_count(pk) for pk in pair_keys)
            per_cat_bump = max(1, int(math.ceil(deficit / float(len(live_cats)))))
            for c in live_cats:
                live_sds = [k for k in sd_rr_by_cat[c] if _pk_has_more((c, k))]
                if not live_sds:
                    continue
                per_sd_bump = max(1, int(math.ceil(per_cat_bump / float(len(live_sds)))))
                for k in live_sds:
                    pk = (c, k)
                    _scan_pk_until(pk, _pk_full_count(pk) + per_sd_bump)

        # Build per-domain interleaved queues (sub-domain round-robin inside each domain),
        # then round-robin across domains so every domain gets balanced representation!
        def _interleave_cat(bucket_map: dict[tuple[str, str], list[LongRec]]) -> dict[str, list[LongRec]]:
            by_c: dict[str, list[LongRec]] = {}
            for c in cat_rr:
                q: list[LongRec] = []
                sds_c = sd_rr_by_cat[c]
                pos = 0
                while True:
                    prog = False
                    for k in sds_c:
                        recs = bucket_map[(c, k)]
                        if pos < len(recs):
                            q.append(recs[pos])
                            prog = True
                    if not prog:
                        break
                    pos += 1
                by_c[c] = q
            return by_c

        full_by_cat = _interleave_cat({pk: full_disjoint_by_pk[pk] + full_offset_by_pk[pk] for pk in pair_keys})
        short_by_cat = _interleave_cat({pk: short_disjoint_by_pk[pk] + short_overlap_by_pk[pk] for pk in pair_keys})
        for by_c in (full_by_cat, short_by_cat):
            pos = 0
            while len(selected) < want:
                progressed = False
                for c in cat_rr:
                    if pos < len(by_c[c]):
                        selected.append(by_c[c][pos])
                        progressed = True
                        if len(selected) >= want:
                            break
                if not progressed:
                    break
                pos += 1

    return (
        [r if length == l_seq else r + [pad_id] * (l_seq - length) for r, length, _, _ in selected],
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
