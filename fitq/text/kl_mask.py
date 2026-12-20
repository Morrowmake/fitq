# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Token-level assistant KL masking, smart chat windowing, and fallback template inference."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any
import warnings
import weakref

import torch

MIN_WINDOW_MASK_TOKENS = 64
MIN_DOC_MASK_TOKENS = 32
DEFAULT_RAW_BURN_IN = 64
_TOK_PROBE_FILES = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json")

# (detect_markers, asst_open_markers, stop_close_markers, next_turn_close_markers)
# stop_close_markers (e.g. <|im_end|>) are predicted by the assistant turn so they are marked True;
# next_turn_close_markers (e.g. <|user|>) belong to the following turn so they are marked False.
_CHAT_MARKER_FAMILIES: tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    (
        ("<|im_start|>", "<|im_end|>"),
        ("<|im_start|>assistant\n", "<|im_start|>assistant"),
        ("<|im_end|>",),
        ("<|im_start|>",),
    ),
    (
        ("<|start_header_id|>", "<|eot_id|>"),
        (
            "<|start_header_id|>assistant<|end_header_id|>\n\n",
            "<|start_header_id|>assistant<|end_header_id|>\n",
            "<|start_header_id|>assistant<|end_header_id|>",
        ),
        ("<|eot_id|>", "<|eom_id|>"),
        ("<|start_header_id|>",),
    ),
    (
        ("<|assistant|>", "<|user|>", "<|system|>"),
        ("<|assistant|>\n", "<|assistant|>"),
        ("<|end|>", "<|endoftext|>", "|||IP_ADDRESS|||"),
        ("<|user|>", "<|system|>", "<|observation|>", "<|tool|>"),
    ),
    (
        ("<start_of_turn>", "<end_of_turn>"),
        ("<start_of_turn>model\n", "<start_of_turn>model"),
        ("<end_of_turn>",),
        ("<start_of_turn>",),
    ),
    (
        ("<|start|>", "<|message|>"),
        ("<|start|>assistant<|message|>", "<|start|>assistant"),
        ("<|end|>", "<|return|>", "<|call|>", "<|eot|>", "<|eom|>"),
        ("<|start|>",),
    ),
    (
        ("<｜User｜>", "<｜Assistant｜>"),
        ("<｜Assistant｜>",),
        ("<｜end▁of▁sentence｜>",),
        ("<｜User｜>",),
    ),
    (
        ("<|message_model|>", "<|message_user|>", "<|message_system|>"),
        ("<|message_model|>", "<|content_thinking|>", "<|content_invoke_tool_json|>"),
        ("<|content_model_end_sampling|>",),
        ("<|message_user|>", "<|message_system|>", "<|message_tool|>"),
    ),
    (
        ("[INST]", "[/INST]"),
        ("[/INST]",),
        ("</s>",),
        ("[INST]", "[TOOL_RESULTS]"),
    ),
)


def effective_window_thresholds(
    seq_len: int,
    *,
    min_prefix_tokens: int = MIN_WINDOW_MASK_TOKENS,
    min_doc_tokens: int = MIN_DOC_MASK_TOKENS,
) -> tuple[int, int]:
    """Scale windowing thresholds gracefully for tiny synthetic seq_len while keeping exact 64/32 for seq_len >= 256."""
    s = max(1, int(seq_len))
    return min(int(min_prefix_tokens), max(4, s // 4)), min(int(min_doc_tokens), max(2, s // 8))


def build_token_kl_mask_from_spans(n_tokens: int, spans: list[tuple[int, int]]) -> list[bool]:
    """Build a token-aligned boolean KL mask of length ``n_tokens`` marking ``[ts, te)`` spans True."""
    n = max(0, int(n_tokens))
    mask = [False] * n
    for ts, te in spans:
        a = max(0, int(ts))
        b = min(n, int(te))
        for i in range(a, b):
            mask[i] = True
    return mask


def build_raw_token_kl_mask(n_tokens: int, *, raw_burn_in: int = DEFAULT_RAW_BURN_IN) -> list[bool]:
    """Build a token-aligned boolean KL mask for a raw unformatted document.

    Excludes the first ``raw_burn_in`` tokens (default ``64``) from loss-side scoring so
    low-context opening positions do not distort Fisher/KL statistics. Pass ``raw_burn_in=0``
    for legacy all-token parity.
    """
    n = max(0, int(n_tokens))
    burn = max(0, int(raw_burn_in))
    if burn == 0:
        return [True] * n
    if burn >= n:
        return [False] * n
    return [False] * burn + [True] * (n - burn)


_THINK_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<|begin_of_thought|>", "<|end_of_thought|>"),
    ("<|thought_start|>", "<|thought_end|>"),
    ("<|think|>", "<|/think|>"),
)
_THINK_PAIR_CACHE: weakref.WeakKeyDictionary[
    Any, dict[tuple[tuple[str, str], ...], list[tuple[tuple[int, ...], tuple[int, ...]]]]
] = weakref.WeakKeyDictionary()
_WS_TOK_CACHE: weakref.WeakKeyDictionary[Any, frozenset[int]] = weakref.WeakKeyDictionary()
_TURN_END_CACHE: weakref.WeakKeyDictionary[Any, list[tuple[int, ...]]] = weakref.WeakKeyDictionary()


def _compiled_ws_token_ids(tok: Any) -> frozenset[int]:
    try:
        cached = _WS_TOK_CACHE.get(tok)
        if cached is not None:
            return cached
    except TypeError:
        cached = None
    ws_ids: set[int] = set()
    for s in (" ", "\n", "\n\n", "\t", "\r", "\r\n", "  "):
        enc = _encode_marker(tok, s)
        if enc is not None and len(enc) == 1:
            ws_ids.add(enc[0])
    out = frozenset(ws_ids)
    try:
        _WS_TOK_CACHE[tok] = out
    except TypeError:
        pass
    return out


def _compiled_turn_end_markers(tok: Any) -> list[tuple[int, ...]]:
    try:
        cached = _TURN_END_CACHE.get(tok)
        if cached is not None:
            return cached
    except TypeError:
        cached = None
    special_set: set[str] | None = None
    if hasattr(tok, "added_tokens_encoder") or hasattr(tok, "all_special_tokens"):
        special_set = set()
        ate = getattr(tok, "added_tokens_encoder", None)
        if isinstance(ate, dict):
            special_set.update(str(k) for k in ate.keys())
        ast = getattr(tok, "all_special_tokens", None)
        if isinstance(ast, (list, tuple, set)):
            special_set.update(str(x) for x in ast)
    markers: set[tuple[int, ...]] = set()
    raw_eos = getattr(tok, "eos_token_id", None)
    if isinstance(raw_eos, (list, tuple)):
        for x in raw_eos:
            try:
                ix = int(x)
                if ix >= 0:
                    markers.add((ix,))
            except (TypeError, ValueError):
                pass
    elif raw_eos is not None:
        try:
            ix = int(raw_eos)
            if ix >= 0:
                markers.add((ix,))
        except (TypeError, ValueError):
            pass
    for delim in _TURN_END_DELIMS:
        enc = _encode_marker(tok, delim)
        if enc is None:
            continue
        if special_set is not None and len(enc) > 1 and delim not in special_set:
            continue
        markers.add(enc)
    out = sorted(markers, key=len, reverse=True)
    try:
        _TURN_END_CACHE[tok] = out
    except TypeError:
        pass
    return out


def _is_empty_think_interior(interior: list[int], tok: Any) -> bool:
    """True iff the token slice between ``<think>`` and ``</think>`` is empty or whitespace-only."""
    if not interior:
        return True
    if len(interior) > 8:
        return False
    if hasattr(tok, "decode"):
        try:
            decoded = tok.decode(interior, skip_special_tokens=False)
            if isinstance(decoded, str):
                return decoded.strip() == ""
        except Exception:
            pass
    ws_ids = _compiled_ws_token_ids(tok)
    return bool(ws_ids) and all(t in ws_ids for t in interior)


def _to_int_list(seq: Any) -> list[int]:
    if isinstance(seq, torch.Tensor):
        return [int(x) for x in seq.reshape(-1).tolist()]
    if isinstance(seq, list):
        return seq
    return [int(x) for x in seq]


def _to_bool_list(seq: Any) -> list[bool]:
    if isinstance(seq, torch.Tensor):
        return [bool(x) for x in seq.bool().reshape(-1).tolist()]
    if isinstance(seq, list):
        return seq
    return [bool(x) for x in seq]


def _find_think_blocks(
    ids_seq: list[int],
    mask_seq: list[bool],
    tok: Any,
    st: Any = None,
) -> tuple[list[tuple[int, int, int, int, bool]], int | None]:
    """Scan ``ids_seq``/``mask_seq`` for assistant think blocks.

    Returns ``(closed_blocks, unclosed_open_start)`` where each closed block is
    ``(open_start, open_end, close_start, close_end, is_empty)``.
    """
    n = min(len(ids_seq), len(mask_seq))
    if n <= 1:
        return [], None
    pairs = _compiled_think_tag_pairs(tok, st=st)
    if not pairs:
        return [], None

    def _open_touches_asst(p: int, k: int) -> bool:
        # Match tags inside masked assistant spans OR immediately preceding one (e.g. Qwen3/Qwen4
        # chat templates emit `<|im_start|>assistant\n<think>\n` or `<think>\n\n</think>\n\n` in
        # add_generation_prompt so `<think>` itself is unmasked while assistant tokens start nearby).
        return all(mask_seq[p : p + k]) or any(mask_seq[p + k : min(n, p + k + 6)])

    def _close_touches_asst(p: int, k: int, open_end: int) -> bool:
        if all(mask_seq[p : p + k]) or any(mask_seq[p + k : min(n, p + k + 6)]):
            return True
        if p > open_end and mask_seq[p - 1]:
            return True
        return False

    closed: list[tuple[int, int, int, int, bool]] = []
    in_think = False
    open_start = -1
    open_end = -1
    active_close: tuple[int, ...] = ()
    pos = 0
    while pos < n:
        if not in_think:
            matched_open = False
            for o_seq, c_seq in pairs:
                ko = len(o_seq)
                if pos + ko <= n and ids_seq[pos] == o_seq[0]:
                    if (ko == 1 or tuple(ids_seq[pos : pos + ko]) == o_seq) and _open_touches_asst(pos, ko):
                        in_think = True
                        open_start = pos
                        open_end = pos + ko
                        active_close = c_seq
                        pos += ko
                        matched_open = True
                        break
            if not matched_open:
                pos += 1
        else:
            kc = len(active_close)
            if kc > 0 and pos + kc <= n and ids_seq[pos] == active_close[0]:
                if (kc == 1 or tuple(ids_seq[pos : pos + kc]) == active_close) and _close_touches_asst(pos, kc, open_end):
                    is_empty = _is_empty_think_interior(ids_seq[open_end:pos], tok)
                    closed.append((open_start, open_end, pos, pos + kc, is_empty))
                    in_think = False
                    open_start = -1
                    open_end = -1
                    active_close = ()
                    pos += kc
                    continue
            pos += 1

    return closed, (open_start if in_think else None)


def _turn_ended_cleanly_after(
    ids_seq: list[int],
    mask_seq: list[bool],
    start_pos: int,
    tok: Any,
) -> bool:
    """True iff an assistant turn after ``start_pos`` emitted answer content and reached natural EOS/turn end."""
    n = min(len(ids_seq), len(mask_seq))
    if start_pos >= n:
        return False
    end_markers = _compiled_turn_end_markers(tok)
    content_masked = 0
    saw_masked = False
    i = start_pos
    while i < n:
        m_end = _match_any_at(ids_seq, i, end_markers) if end_markers else None
        if m_end is not None:
            if content_masked >= 1:
                return True
            i += len(m_end)
            continue
        if mask_seq[i]:
            saw_masked = True
            content_masked += 1
        elif saw_masked:
            # Assistant mask transitioned True -> False (turn ended cleanly before padding / EOS / next turn)
            return content_masked >= 1
        i += 1
    return False


def _compiled_think_tag_pairs(tok: Any, st: Any = None) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    extra_pairs: list[tuple[str, str]] = []
    chat = getattr(st, "chat", None) if st is not None else None
    if isinstance(chat, dict):
        ts = chat.get("think_start")
        te = chat.get("think_end")
        if isinstance(ts, str) and ts.strip() and isinstance(te, str) and te.strip():
            extra_pairs.append((ts, te))
        for extra in chat.get("extra_think_tags") or ():
            if isinstance(extra, (list, tuple)) and len(extra) == 2:
                s, e = extra
                if isinstance(s, str) and s.strip() and isinstance(e, str) and e.strip():
                    extra_pairs.append((s, e))
    pair_key = tuple(dict.fromkeys((*extra_pairs, *_THINK_TAG_PAIRS)))
    tok_cache: dict[tuple[tuple[str, str], ...], list[tuple[tuple[int, ...], tuple[int, ...]]]] | None = None
    try:
        tok_cache = _THINK_PAIR_CACHE.get(tok)
        if tok_cache is not None and pair_key in tok_cache:
            return tok_cache[pair_key]
    except TypeError:
        tok_cache = None

    encoded: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for open_s, close_s in pair_key:
        o_seq = _encode_marker(tok, open_s)
        c_seq = _encode_marker(tok, close_s)
        if o_seq is not None and c_seq is not None and (o_seq, c_seq) not in seen:
            seen.add((o_seq, c_seq))
            encoded.append((o_seq, c_seq))
    encoded.sort(key=lambda pair: len(pair[0]), reverse=True)
    try:
        if tok_cache is None:
            tok_cache = {}
            _THINK_PAIR_CACHE[tok] = tok_cache
        tok_cache[pair_key] = encoded
    except TypeError:
        pass
    return encoded


def window_truncates_inside_think(
    win_ids: Any,
    win_mask: Any,
    tok: Any,
    st: Any = None,
    *,
    min_post_think_tokens: int = MIN_DOC_MASK_TOKENS,
) -> bool:
    """Return True iff ``win_ids`` opens a non-empty think block inside a masked assistant span and either
    never reaches its closing tag or gets cut off with fewer than ``min_post_think_tokens`` masked tokens
    after closing (ignoring empty ``<think></think>`` stubs and natural-EOS completed short replies)."""
    if tok is None or win_ids is None or win_mask is None:
        return False
    ids_seq = _to_int_list(win_ids)
    mask_seq = _to_bool_list(win_mask)
    n = min(len(ids_seq), len(mask_seq))
    if n <= 1:
        return False

    closed_blocks, unclosed_open = _find_think_blocks(ids_seq, mask_seq, tok, st=st)
    if unclosed_open is not None:
        return True
    non_empty = [blk for blk in closed_blocks if not blk[4]]
    if not non_empty:
        return False
    last_close_end = non_empty[-1][3]
    eff_min_post = min(int(min_post_think_tokens), max(2, n // 8))
    post_masked = sum(1 for v in mask_seq[last_close_end:n] if v)
    if post_masked >= eff_min_post:
        return False
    if post_masked > 0 and _turn_ended_cleanly_after(ids_seq, mask_seq, last_close_end, tok):
        return False
    return True


def _base_chat_window_start(
    doc_mask: Any,
    seq_len: int,
    *,
    min_prefix_tokens: int = MIN_WINDOW_MASK_TOKENS,
    min_doc_tokens: int = MIN_DOC_MASK_TOKENS,
) -> tuple[int, int]:
    s = int(seq_len)
    if isinstance(doc_mask, torch.Tensor):
        m = doc_mask.bool().reshape(-1)
        n_tok = int(m.numel())
        if n_tok <= s:
            return 0, n_tok
        eff_pref, eff_doc = effective_window_thresholds(
            s, min_prefix_tokens=min_prefix_tokens, min_doc_tokens=min_doc_tokens
        )
        if int(m[:s].sum().item()) >= eff_pref:
            return 0, n_tok
        if int(m.sum().item()) < eff_doc:
            return 0, n_tok
        nz = torch.nonzero(m, as_tuple=False)
        if nz.numel() == 0:
            return 0, n_tok
        a0 = int(nz[0].item())
        center = max(0, min(a0 - s // 2, n_tok - s))
        if int(m[center : center + s].sum().item()) >= eff_pref:
            return center, n_tok
        cs = torch.zeros(n_tok + 1, dtype=torch.int32)
        cs[1:] = m.to(torch.int32).cumsum(0)
        win_sums = cs[s:] - cs[:-s]
        return int(torch.argmax(win_sums).item()), n_tok

    n_tok = len(doc_mask)
    if n_tok <= s:
        return 0, n_tok
    eff_pref, eff_doc = effective_window_thresholds(
        s, min_prefix_tokens=min_prefix_tokens, min_doc_tokens=min_doc_tokens
    )
    if sum(1 for v in doc_mask[:s] if v) >= eff_pref:
        return 0, n_tok
    total = sum(1 for v in doc_mask if v)
    if total < eff_doc:
        return 0, n_tok
    a0 = next((i for i, v in enumerate(doc_mask) if v), 0)
    center = max(0, min(a0 - s // 2, n_tok - s))
    if sum(1 for v in doc_mask[center : center + s] if v) >= eff_pref:
        return center, n_tok
    cur = sum(1 for v in doc_mask[:s] if v)
    best_s, best_v = 0, cur
    for start in range(1, n_tok - s + 1):
        cur += (1 if doc_mask[start + s - 1] else 0) - (1 if doc_mask[start - 1] else 0)
        if cur > best_v:
            best_v = cur
            best_s = start
    return best_s, n_tok


def select_chat_window_start(
    doc_mask: Any,
    seq_len: int,
    *,
    min_prefix_tokens: int = MIN_WINDOW_MASK_TOKENS,
    min_doc_tokens: int = MIN_DOC_MASK_TOKENS,
    doc_ids: Any = None,
    tok: Any = None,
    st: Any = None,
    min_post_think_tokens: int = MIN_DOC_MASK_TOKENS,
    allow_drop_prompt: bool = False,
) -> int:
    """Choose a contiguous ``seq_len`` window start so long system prompts shift into real assistant turns.

    If ``doc_mask[:seq_len]`` already has ``>= min_prefix_tokens`` True entries (exact 64 for ``seq_len >= 256``),
    starts at ``0``. Otherwise centers around the first assistant token (or sliding-window argmax for multi-turn
    docs). When ``doc_ids`` and ``tok`` are provided and the initial window would truncate mid-``<think>``,
    shifts forward cleanly past ``</think>`` whenever assistant answer tokens can be captured while keeping
    preceding prompt context (or past the think body when ``allow_drop_prompt=True``).
    """
    s = int(seq_len)
    if s <= 0:
        return 0
    w0, n_tok = _base_chat_window_start(
        doc_mask, s, min_prefix_tokens=min_prefix_tokens, min_doc_tokens=min_doc_tokens
    )
    if doc_ids is None or tok is None or n_tok <= s:
        return w0

    ids_list = _to_int_list(doc_ids)
    mask_list = _to_bool_list(doc_mask)
    if len(ids_list) < n_tok:
        n_tok = len(ids_list)
        if n_tok <= s:
            return 0
        w0 = min(w0, n_tok - s)

    if not window_truncates_inside_think(
        ids_list[w0 : w0 + s],
        mask_list[w0 : w0 + s],
        tok,
        st=st,
        min_post_think_tokens=min_post_think_tokens,
    ):
        return w0

    closed_blocks, _ = _find_think_blocks(ids_list, mask_list, tok, st=st)
    non_empty = [blk for blk in closed_blocks if not blk[4] and blk[3] > w0]
    if not non_empty:
        return w0

    eff_post = min(int(min_post_think_tokens), max(2, s // 8))
    for open_start, _open_end, _close_start, close_end, _is_empty in non_empty:
        post_tot = sum(1 for v in mask_list[close_end:n_tok] if v)
        if post_tot == 0:
            continue
        prompt_keep = 0 if allow_drop_prompt else min(64, open_start)
        max_cand = (n_tok - s) if allow_drop_prompt else min(n_tok - s, max(0, open_start - prompt_keep))
        want_end = min(n_tok, close_end + min(post_tot, eff_post))
        min_cand = max(0, want_end - s)
        if min_cand > max_cand:
            continue
        ideal = max(0, min(n_tok - s, close_end - s // 2))
        cand = min(max_cand, max(min_cand, ideal))
        if not window_truncates_inside_think(
            ids_list[cand : cand + s],
            mask_list[cand : cand + s],
            tok,
            st=st,
            min_post_think_tokens=min_post_think_tokens,
        ):
            return cand
    return w0


def _encode_marker(tok: Any, text: str) -> tuple[int, ...] | None:
    try:
        raw = tok.encode(text, add_special_tokens=False)
    except Exception:
        return None
    if hasattr(raw, "flatten") and hasattr(raw, "tolist"):
        ids = tuple(int(x) for x in raw.flatten().tolist())
    elif isinstance(raw, (list, tuple)):
        ids = tuple(int(x) for x in raw)
    else:
        return None
    return ids if ids else None


def _find_subseq(seq: list[int], needle: tuple[int, ...], start: int = 0) -> int:
    k = len(needle)
    if k == 0 or k > len(seq) - start:
        return -1
    first = needle[0]
    limit = len(seq) - k + 1
    i = start
    while i < limit:
        try:
            pos = seq.index(first, i, limit)
        except ValueError:
            return -1
        if k == 1 or tuple(seq[pos : pos + k]) == needle:
            return pos
        i = pos + 1
    return -1


def _match_any_at(seq: list[int], pos: int, needles: list[tuple[int, ...]]) -> tuple[int, ...] | None:
    n = len(seq)
    for nd in needles:
        k = len(nd)
        if pos + k <= n and tuple(seq[pos : pos + k]) == nd:
            return nd
    return None


def infer_kl_mask_from_tokens(
    ids: torch.Tensor,
    tok: Any,
    *,
    raw_burn_in: int = DEFAULT_RAW_BURN_IN,
) -> torch.Tensor | None:
    """Infer a token-aligned ``bool[B, S]`` KL mask for prebuilt ``tokens.pt`` directories without ``kl_mask.pt``.

    Detects common chat-template markers per row:
      - Rows containing chat-template markers score ONLY assistant turn spans (and 0 tokens / all-False
        if a chat row contains only system/user prompt tokens, never falling back to all-True).
      - Rows with no chat-template markers (raw prose/code/papers) score tokens after ``raw_burn_in``
        (default ``64``; pass ``0`` for legacy all-token parity).
    """
    if tok is None or not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.numel() == 0:
        return None
    special_set: set[str] | None = None
    has_special_meta = hasattr(tok, "added_tokens_encoder") or hasattr(tok, "all_special_tokens")
    if has_special_meta:
        special_set = set()
        ate = getattr(tok, "added_tokens_encoder", None)
        if isinstance(ate, dict):
            special_set.update(str(k) for k in ate.keys())
        ast = getattr(tok, "all_special_tokens", None)
        if isinstance(ast, (list, tuple, set)):
            special_set.update(str(x) for x in ast)

    def _is_special_sentinel(s: str) -> bool:
        return s.startswith("<|") or s.startswith("<｜") or s in ("<start_of_turn>", "<end_of_turn>")

    compiled: list[tuple[bool, list[tuple[int, ...]], list[tuple[int, ...]], list[tuple[int, ...]], list[tuple[int, ...]]]] = []
    for det_s, open_s, stop_s, next_s in _CHAT_MARKER_FAMILIES:
        det: list[tuple[int, ...]] = []
        has_single_tok_det = False
        for s in det_s:
            e = _encode_marker(tok, s)
            if e is None:
                continue
            if special_set is not None and _is_special_sentinel(s) and len(e) > 1 and s not in special_set:
                continue
            if len(e) == 1:
                has_single_tok_det = True
            det.append(e)
        opens = sorted(
            {e for s in open_s if (e := _encode_marker(tok, s)) is not None},
            key=len,
            reverse=True,
        )
        stops = sorted(
            {e for s in stop_s if (e := _encode_marker(tok, s)) is not None},
            key=len,
            reverse=True,
        )
        nexts = sorted(
            {e for s in next_s if (e := _encode_marker(tok, s)) is not None},
            key=len,
            reverse=True,
        )
        if det and opens:
            compiled.append((has_single_tok_det, det, opens, stops, nexts))
    if not compiled:
        return None
    # Prefer native single-token special-marker families over multi-token plain-text families.
    compiled.sort(key=lambda item: not item[0])

    B, S = int(ids.shape[0]), int(ids.shape[1])
    burn = max(0, int(raw_burn_in))
    out = torch.ones((B, S), dtype=torch.bool)
    empty_chat_rows = 0
    for r in range(B):
        row = [int(x) for x in ids[r].tolist()]
        matched_fam = None
        fallback_fam = None
        for _single, det, opens, stops, nexts in compiled:
            if any(_find_subseq(row, d_seq) >= 0 for d_seq in det):
                if any(_find_subseq(row, o_seq) >= 0 for o_seq in opens):
                    matched_fam = (det, opens, stops, nexts)
                    break
                if fallback_fam is None:
                    fallback_fam = (det, opens, stops, nexts)
        if matched_fam is None:
            matched_fam = fallback_fam
        if matched_fam is None:
            if burn > 0:
                out[r, : min(S, burn)] = False
            continue
        _det, opens, stops, nexts = matched_fam
        row_mask = [False] * S
        pos = 0
        in_asst = False
        while pos < S:
            if not in_asst:
                m_open = _match_any_at(row, pos, opens)
                if m_open is not None:
                    pos += len(m_open)
                    in_asst = True
                    continue
                pos += 1
            else:
                m_stop = _match_any_at(row, pos, stops)
                if m_stop is not None:
                    for k in range(len(m_stop)):
                        row_mask[pos + k] = True
                    pos += len(m_stop)
                    in_asst = False
                    continue
                m_next = _match_any_at(row, pos, nexts)
                if m_next is not None:
                    in_asst = False
                    continue
                row_mask[pos] = True
                pos += 1
        if not any(row_mask):
            empty_chat_rows += 1
        out[r] = torch.tensor(row_mask, dtype=torch.bool)
    if empty_chat_rows > 0:
        warnings.warn(
            f"infer_kl_mask_from_tokens: {empty_chat_rows}/{B} chat-formatted row(s) had 0 assistant tokens "
            "and were masked all-False (0 scored tokens).",
            UserWarning,
            stacklevel=2,
        )
    return out


def summarize_kl_mask(
    kl_mask: torch.Tensor | None,
    row_domains: list[str],
    seq_len: int,
    *,
    source: str = "none",
) -> dict[str, Any]:
    """Compute per-run and per-domain next-token KL mask coverage diagnostics for ``sensitivity.json``.

    Matches ``fitq/eval.py`` next-token alignment: hidden position ``t`` predicts ``ids[t + 1]``,
    so prediction positions are ``kl_mask[:, 1:]`` when ``kl_mask`` is present (and ``seq_len > 1``).
    """
    n_rows = len(row_domains)
    s = max(1, int(seq_len))
    by_dom_idx: dict[str, list[int]] = {}
    for idx, d in enumerate(row_domains):
        by_dom_idx.setdefault(d, []).append(idx)

    if kl_mask is None:
        tot = n_rows * s
        by_dom = {
            d: {
                "rows": len(idxs),
                "total_tokens": len(idxs) * s,
                "scored_tokens": len(idxs) * s,
                "scored_fraction": 1.0,
                "empty_masked_rows": 0,
                "fallback_unmasked_rows": 0,
            }
            for d, idxs in sorted(by_dom_idx.items())
        }
        return {
            "source": str(source),
            "alignment": "all_positions",
            "total_tokens": tot,
            "scored_tokens": tot,
            "scored_fraction": 1.0 if tot > 0 else 0.0,
            "empty_masked_rows": 0,
            "fallback_unmasked_rows": 0,
            "by_domain": by_dom,
        }

    pred_mask = kl_mask[:, 1:].bool() if (kl_mask.shape[1] > 1) else kl_mask.bool()
    pred_len = int(pred_mask.shape[1])
    row_scored = [int(pred_mask[r].sum().item()) for r in range(n_rows)]
    tot = n_rows * pred_len
    scored = sum(row_scored)
    empty_rows = sum(1 for c in row_scored if c == 0)
    by_dom = {}
    for d, idxs in sorted(by_dom_idx.items()):
        d_tot = len(idxs) * pred_len
        d_scored = sum(row_scored[i] for i in idxs)
        d_empty = sum(1 for i in idxs if row_scored[i] == 0)
        by_dom[d] = {
            "rows": len(idxs),
            "total_tokens": d_tot,
            "scored_tokens": d_scored,
            "scored_fraction": round(float(d_scored) / float(max(1, d_tot)), 6),
            "empty_masked_rows": d_empty,
            "fallback_unmasked_rows": 0,
        }
    return {
        "source": str(source),
        "alignment": "next_token_shifted",
        "total_tokens": tot,
        "scored_tokens": scored,
        "scored_fraction": round(float(scored) / float(max(1, tot)), 6),
        "empty_masked_rows": empty_rows,
        "fallback_unmasked_rows": 0,
        "by_domain": by_dom,
    }


def try_load_model_tokenizer(model_dir: Path | str | None) -> Any:
    """Load local HF tokenizer from ``model_dir`` when tokenizer files exist; else return ``None`` cleanly."""
    if model_dir is None:
        return None
    mp = Path(model_dir)
    if not mp.is_dir() or not any((mp / f).is_file() for f in _TOK_PROBE_FILES):
        return None
    try:
        from transformers import AutoTokenizer
        trc = os.environ.get("FITQ_TRUST_REMOTE_CODE", "").strip().lower() in ("1", "true", "yes")
        try:
            return AutoTokenizer.from_pretrained(str(mp), trust_remote_code=trc, local_files_only=True)
        except Exception:
            compat = mp / "tokenizer-compat"
            if compat.is_dir():
                return AutoTokenizer.from_pretrained(str(compat), trust_remote_code=False, local_files_only=True)
            return None
    except Exception:
        return None


def load_or_infer_kl_mask(
    text_dir: Path | str | None,
    ids: torch.Tensor,
    *,
    model_dir: Path | str | None = None,
    tokenizer: Any = None,
    raw_burn_in: int = DEFAULT_RAW_BURN_IN,
) -> tuple[torch.Tensor | None, str]:
    """Load ``kl_mask.pt`` alongside ``tokens.pt`` when present (verifying manifest SHA-256), else infer."""
    if text_dir is not None:
        p = Path(text_dir)
        mp = (p / "kl_mask.pt") if p.is_dir() else None
        expected_sha: str | None = None
        man_p = (p / "manifest.json") if p.is_dir() else None
        if man_p is not None and man_p.is_file():
            try:
                man = json.loads(man_p.read_text(encoding="utf-8"))
                rec = (man.get("files") or {}).get("kl_mask.pt")
                if isinstance(rec, dict) and rec.get("mask_sha256"):
                    expected_sha = str(rec["mask_sha256"])
            except (OSError, json.JSONDecodeError) as e:
                raise RuntimeError(f"failed reading calibration manifest {man_p}: {e}") from e
        if expected_sha is not None and (mp is None or not mp.is_file()):
            raise RuntimeError(
                f"calibration manifest {man_p} declares kl_mask.pt (sha256={expected_sha[:12]}...) but file is missing"
            )
        if mp is not None and mp.is_file():
            raw = torch.load(mp, map_location="cpu", weights_only=True)
            if (
                not isinstance(raw, torch.Tensor)
                or raw.ndim != 2
                or int(raw.shape[0]) < int(ids.shape[0])
                or int(raw.shape[1]) < int(ids.shape[1])
            ):
                raise RuntimeError(
                    f"kl_mask.pt at {mp} has incompatible shape {getattr(raw, 'shape', type(raw))} "
                    f"for ids {tuple(ids.shape)}"
                )
            if expected_sha is not None:
                actual_sha = kl_mask_sha256(raw)
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"kl_mask.pt SHA-256 mismatch at {mp}: expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
                    )
            return raw[: int(ids.shape[0]), : int(ids.shape[1])].to(torch.bool).contiguous(), "file"
    tok = tokenizer if tokenizer is not None else try_load_model_tokenizer(model_dir)
    if tok is not None:
        inferred = infer_kl_mask_from_tokens(ids, tok, raw_burn_in=raw_burn_in)
        if inferred is not None:
            return inferred.contiguous(), "inferred"
    return None, "none"


def kl_mask_sha256(kl_mask: torch.Tensor) -> str:
    """Deterministic SHA-256 of a 2D boolean KL mask tensor."""
    m = kl_mask.detach().cpu().to(torch.bool).contiguous()
    return hashlib.sha256(m.view(torch.uint8).numpy().tobytes()).hexdigest()


def kl_mask_to_hout_scale(kl_mask: torch.Tensor) -> torch.Tensor:
    """Convert token-aligned ``bool[N, S]`` ``kl_mask`` into next-token Fisher gradient scale ``float32[N, S]``.

    Matches ``fitq/eval.py`` and ``auto_sensitivity.py`` next-token alignment:
      - ``logits[t]`` predicts ``ids[t + 1]``, so position ``t in [0, S - 1)`` gets ``1.0`` iff ``kl_mask[r, t + 1]`` is True.
      - Position ``S - 1`` predicts beyond the window and receives ``0.0`` (for ``S > 1``).
      - Rows with 0 scored positions remain all ``0.0`` (contributing 0 loss-side gradient, never silently
        scoring prompt tokens) and emit an explicit warning.
    """
    m = kl_mask.detach().cpu().to(torch.bool).contiguous()
    N, S = int(m.shape[0]), int(m.shape[1])
    scale = torch.zeros((N, S), dtype=torch.float32)
    if S <= 1:
        scale[:] = m.float()
    else:
        scale[:, :-1] = m[:, 1:].float()
    empty_rows = scale.sum(dim=1) <= 0.0
    n_empty = int(empty_rows.sum().item())
    if n_empty > 0:
        warnings.warn(
            f"kl_mask_to_hout_scale: {n_empty}/{N} row(s) have 0 scored tokens and will contribute 0.0 Fisher gradient.",
            UserWarning,
            stacklevel=2,
        )
    return scale


def common_prefix_len(a: Any, b: Any) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def tool_call_anchor(msg: dict[str, Any]) -> str:
    """Extract a short literal anchor string from OpenAI/HF ``tool_calls`` or ``function_call`` for fallback span alignment."""
    tc = msg.get("tool_calls")
    if isinstance(tc, list):
        for item in tc:
            if not isinstance(item, dict):
                continue
            fn = item.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"].strip():
                return fn["name"].strip()
            if isinstance(item.get("name"), str) and item["name"].strip():
                return item["name"].strip()
    fc = msg.get("function_call")
    if isinstance(fc, dict) and isinstance(fc.get("name"), str) and fc["name"].strip():
        return fc["name"].strip()
    return ""


_TOOL_CALL_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<tool_call>", "</tool_call>"),
    ("<|content_invoke_tool_json|>", "<|end_message|>"),
    ("<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>"),
    ("<｜DSML｜ calls>", "</｜DSML｜ calls>"),
    ("<|python_tag|>", "<|eom_id|>"),
    ("<atem:function_calls>", "</atem:function_calls>"),
    ("[TOOL_CALLS]", "</s>"),
)

_TURN_END_DELIMS: tuple[str, ...] = (
    "<|im_end|>",
    "<|content_model_end_sampling|>",
    "<|end_message|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<end_of_turn>",
    "<｜end▁of▁sentence｜>",
    "<|eot|>",
    "<|eom|>",
    "<|end|>",
    "</s>",
)


def locate_fallback_assistant_span(
    full_str: str,
    norm_msgs: list[dict[str, Any]],
    msg_index: int,
    cursor: int,
    *,
    rc: str,
    rc_s: str,
    content: str,
    content_s: str,
    has_tc: bool,
    tc_anchor: str,
) -> tuple[int | None, int | None]:
    """Fallback character-span locator for multi-turn thinking-stripping templates where prefix rendering diverges.

    Locates the current assistant turn BEFORE searching for ``next_bound`` so a short later user/tool message
    occurring earlier in the conversation cannot truncate or drop the current turn, and supports all major
    tool-call tag families so tool arguments remain scored.
    """
    n_full = len(full_str)
    rc_idx = full_str.find(rc, cursor) if rc_s else -1
    if rc_idx < 0 and rc_s and rc_s != rc:
        rc_idx = full_str.find(rc_s, cursor)
    c_idx, c_len = -1, 0
    if content_s:
        search_from = (rc_idx + len(rc_s)) if rc_idx >= 0 else cursor
        c_idx, c_len = full_str.find(content, search_from), len(content)
        if c_idx < 0 and content_s != content:
            c_idx, c_len = full_str.find(content_s, search_from), len(content_s)

    tc_idx, tc_end = -1, -1
    tc_close_tag: str | None = None
    tc_anchor_end = -1
    if has_tc:
        search_from = max(
            cursor,
            (c_idx + c_len) if c_idx >= 0 else ((rc_idx + len(rc_s)) if rc_idx >= 0 else cursor),
        )
        tc_anchor_idx = full_str.find(tc_anchor, search_from) if tc_anchor else -1
        if tc_anchor_idx >= 0:
            tc_anchor_end = tc_anchor_idx + len(tc_anchor)
        best_open, best_close = -1, None
        for o_tag, cl_tag in _TOOL_CALL_TAG_PAIRS:
            pos = full_str.find(o_tag, search_from)
            if pos >= 0 and (best_open < 0 or pos < best_open):
                best_open, best_close = pos, cl_tag
        if best_open >= 0 and (tc_anchor_idx < 0 or best_open <= tc_anchor_idx):
            tc_idx, tc_close_tag = best_open, best_close
        elif tc_anchor_idx >= 0:
            tc_idx = tc_anchor_idx

    after_body = max(
        cursor,
        (rc_idx + len(rc_s)) if rc_idx >= 0 else cursor,
        (c_idx + c_len) if c_idx >= 0 else cursor,
        tc_anchor_end if tc_anchor_end >= 0 else (tc_idx if tc_idx >= 0 else cursor),
    )
    next_bound = n_full
    for j in range(msg_index + 1, len(norm_msgs)):
        nxt_txt = str(norm_msgs[j].get("content", "")).strip()
        if nxt_txt:
            nb = full_str.find(nxt_txt, after_body)
            if nb >= 0:
                next_bound = nb
                break

    if rc_idx >= next_bound:
        rc_idx = -1
    if c_idx >= next_bound:
        c_idx, c_len = -1, 0
    if tc_idx >= next_bound:
        tc_idx = -1

    if tc_idx >= 0:
        tc_close = full_str.rfind(tc_close_tag, tc_idx, next_bound) if tc_close_tag else -1
        if tc_close >= tc_idx and tc_close_tag:
            tc_end = min(next_bound, tc_close + len(tc_close_tag))
        else:
            best_delim = -1
            for d_tag in _TURN_END_DELIMS:
                dp = full_str.find(d_tag, max(tc_idx, tc_anchor_end), next_bound)
                if dp >= 0 and (best_delim < 0 or dp < best_delim):
                    best_delim = dp
            tc_end = best_delim if best_delim > tc_idx else next_bound
    starts = [p for p in (rc_idx, c_idx, tc_idx) if p >= 0]
    if not starts:
        return None, None
    c_start = min(starts)
    end_candidates = []
    if rc_idx >= 0:
        end_candidates.append(rc_idx + len(rc_s))
    if c_idx >= 0:
        end_candidates.append(c_idx + c_len)
    if tc_end >= 0:
        end_candidates.append(tc_end)
    return c_start, min(next_bound, max(end_candidates))


def resolve_pad_token_id(tok: Any) -> int:
    for attr in ("eos_token_id", "pad_token_id", "bos_token_id"):
        raw = getattr(tok, attr, None)
        if isinstance(raw, (list, tuple)):
            raw = raw[0] if raw else None
        if raw is not None:
            try:
                val = int(raw)
                if val >= 0:
                    return val
            except (TypeError, ValueError):
                pass
    return 0


def pack_stream_docs_guarded(
    docs: list[tuple[list[int], list[bool], bool]],
    seq_len: int,
    eos_id: int,
    tok: Any,
    *,
    max_rows: int | None = None,
    st: Any = None,
    think_guard_fn: Any = None,
    conv_seam_width: int = 1,
) -> tuple[list[list[int]], list[list[bool]], list[tuple[list[int], list[bool], bool]]]:
    """Pack short/remainder documents into ``seq_len`` rows with EOS separators without slicing mid-``<think>``.

    Whenever appending a chat document across the ``seq_len`` boundary would leave an unclosed ``<think>``
    or cut off its final answer, that document is deferred until the next row starts cleanly at offset 0.
    If no remaining document can fill the trailing gap without slicing mid-``<think>``, the current row is
    closed cleanly with right-padded ``eos_id`` (``kl_mask=False``) so the deferred document stays intact.
    When ``conv_seam_width > 1``, masks the first ``conv_seam_width - 1`` tokens after each stitched EOS seam.
    """
    s = int(seq_len)
    cap = int(max_rows) if (max_rows is not None and max_rows > 0) else None
    guard = think_guard_fn if think_guard_fn is not None else window_truncates_inside_think
    seam_k = max(0, int(conv_seam_width) - 1)

    pending: list[tuple[list[int], list[bool], bool]] = [
        (d_ids, d_mask, bool(is_chat)) for d_ids, d_mask, is_chat in docs if d_ids
    ]
    deferred: list[tuple[list[int], list[bool], bool]] = []
    rows: list[list[int]] = []
    masks: list[list[bool]] = []
    cur_ids: list[int] = []
    cur_mask: list[bool] = []

    while (pending or deferred) and (cap is None or len(rows) < cap):
        if not pending:
            if cur_ids:
                pad_n = s - len(cur_ids)
                rows.append(cur_ids + [int(eos_id)] * pad_n)
                masks.append(cur_mask + [False] * pad_n)
                cur_ids = []
                cur_mask = []
                pending = deferred
                deferred = []
                continue
            break

        d_ids, d_mask, is_chat = pending.pop(0)
        if not d_ids:
            continue
        if cur_ids and seam_k > 0:
            k = min(seam_k, len(d_mask))
            eff_mask = [False] * k + list(d_mask[k:])
        else:
            eff_mask = d_mask
        space = s - len(cur_ids)
        if len(d_ids) + 1 <= space:
            cur_ids.extend(d_ids)
            cur_ids.append(int(eos_id))
            cur_mask.extend(eff_mask)
            cur_mask.append(False)
            if len(cur_ids) == s:
                rows.append(cur_ids)
                masks.append(cur_mask)
                cur_ids = []
                cur_mask = []
                if deferred:
                    pending = deferred + pending
                    deferred = []
        elif len(d_ids) == space:
            cur_ids.extend(d_ids)
            cur_mask.extend(eff_mask)
            rows.append(cur_ids)
            masks.append(cur_mask)
            cur_ids = []
            cur_mask = []
            if deferred:
                pending = deferred + pending
                deferred = []
        else:
            if is_chat and tok is not None:
                cand_ids = cur_ids + d_ids[:space]
                cand_mask = cur_mask + eff_mask[:space]
                if guard(cand_ids, cand_mask, tok, st=st) or guard(d_ids[:space], eff_mask[:space], tok, st=st):
                    deferred.append((d_ids, d_mask, is_chat))
                    continue
            cur_ids.extend(d_ids[:space])
            cur_mask.extend(eff_mask[:space])
            rows.append(cur_ids)
            masks.append(cur_mask)
            rem = (d_ids[space:], d_mask[space:], is_chat)
            cur_ids = []
            cur_mask = []
            if deferred:
                pending = deferred + ([rem] if rem[0] else []) + pending
                deferred = []
            elif rem[0]:
                pending.insert(0, rem)

    leftover: list[tuple[list[int], list[bool], bool]] = []
    if cur_ids:
        if cur_ids[-1] == int(eos_id) and not cur_mask[-1]:
            cur_ids = cur_ids[:-1]
            cur_mask = cur_mask[:-1]
        if cur_ids:
            leftover.append((cur_ids, cur_mask, True))
    leftover.extend(deferred)
    leftover.extend(pending)
    return rows, masks, leftover


def allocate_single_doc_rows_by_tokens(
    row_lens_by_cat: dict[str, list[int]],
    target_tokens: int,
    weights: dict[str, float] | None,
    *,
    max_rows: int | None = None,
    strict_missing: bool = True,
    error_cls: type[Exception] = ValueError,
) -> dict[str, int]:
    """Allocate per-category row counts in ``single-doc`` mode to match ``target_tokens`` active tokens
    while preserving domain token-share proportions (water-filling if a domain runs out of documents)."""
    cats = sorted(k for k, v in row_lens_by_cat.items() if v)
    if not cats:
        return {}
    if target_tokens <= 0:
        return {c: 0 for c in cats}
    tot_avail_toks = {c: sum(int(x) for x in row_lens_by_cat[c]) for c in cats}
    tot_all_toks = sum(tot_avail_toks.values())
    if weights is None:
        w = {c: float(tot_avail_toks[c]) / float(max(1, tot_all_toks)) for c in cats}
    else:
        if strict_missing:
            missing = [c for c in weights if c not in row_lens_by_cat or not row_lens_by_cat[c]]
            if missing:
                raise error_cls(
                    f"--domain-weights references categories not found in text input: {missing} (have {cats})"
                )
        w_sum = sum(weights.get(c, 0.0) for c in cats)
        if w_sum <= 0.0:
            if strict_missing:
                raise error_cls("--domain-weights leaves 0 weight on available categories")
            w = {c: float(tot_avail_toks[c]) / float(max(1, tot_all_toks)) for c in cats}
        else:
            w = {c: weights.get(c, 0.0) / w_sum for c in cats}

    cap = int(max_rows) if (max_rows is not None and max_rows > 0) else None
    take = {c: 0 for c in cats}
    toks = {c: 0 for c in cats}
    tot_rows = 0
    tot_toks = 0
    while tot_toks < int(target_tokens) and (cap is None or tot_rows < cap):
        active = [c for c in cats if w[c] > 0.0 and take[c] < len(row_lens_by_cat[c])]
        if not active:
            break
        best = min(active, key=lambda c: (float(toks[c]) / w[c], c))
        rlen = int(row_lens_by_cat[best][take[best]])
        take[best] += 1
        toks[best] += rlen
        tot_rows += 1
        tot_toks += rlen
    return take


def resolve_active_domain_weights(
    active_domains: list[str] | tuple[str, ...],
    domain_weights: dict[str, float] | None,
    *,
    error_cls: type[Exception] = ValueError,
) -> dict[str, float]:
    """Resolve normalized target weights summing to ``1.0`` across ``active_domains``.

    When ``domain_weights`` is ``None``, returns uniform weights ``1 / len(active_domains)``.
    When ``domain_weights`` is explicit, refuses missing active domains or non-positive totals
    rather than silently reweighting.
    """
    doms = sorted(dict.fromkeys(str(d) for d in active_domains))
    if not doms:
        return {}
    if domain_weights is None:
        u = 1.0 / float(len(doms))
        return {d: u for d in doms}
    if not isinstance(domain_weights, dict):
        raise error_cls(f"domain_weights must be a dict[str, float] or None, got {type(domain_weights).__name__}")
    missing = [d for d in doms if d not in domain_weights]
    if missing:
        raise error_cls(
            f"declared domain_weights missing active calibration domain(s): {missing} "
            f"(declared={sorted(domain_weights.keys())})"
        )
    raw: dict[str, float] = {}
    for d in doms:
        val = float(domain_weights[d])
        if not math.isfinite(val) or val < 0.0:
            raise error_cls(f"domain_weights[{d!r}] must be finite and >= 0, got {domain_weights[d]!r}")
        raw[d] = val
    tot = sum(raw.values())
    if tot <= 0.0:
        raise error_cls("declared domain_weights assign 0 total weight to active calibration domains")
    return {d: raw[d] / tot for d in doms}


def hout_domain_scales_sha256(scales: torch.Tensor) -> str:
    """Deterministic SHA-256 digest of a float32 ``[N]`` per-row ``H_out`` domain gradient scale tensor."""
    t = scales.detach().cpu().to(torch.float32).contiguous()
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def load_manifest_domain_weights(text_dir: str | Path | None) -> tuple[dict[str, float] | None, list[str] | None]:
    """Load ``(domain_weights, row_categories)`` from ``text_dir/manifest.json`` when present."""
    if text_dir is None:
        return None, None
    mp = Path(text_dir) / "manifest.json"
    if not mp.is_file():
        return None, None
    try:
        man = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None
    if not isinstance(man, dict):
        return None, None
    dw_raw = man.get("domain_weights")
    cats_raw = man.get("row_categories")
    dw = (
        {str(k): float(v) for k, v in dw_raw.items()}
        if isinstance(dw_raw, dict) and dw_raw
        else None
    )
    cats = (
        [str(c) for c in cats_raw]
        if isinstance(cats_raw, list) and cats_raw
        else None
    )
    return dw, cats


def compute_hout_domain_row_scales(
    text_dir: str | Path | None,
    n_rows: int,
    seq_len: int,
    *,
    kl_mask: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    domain_weights: dict[str, float] | None = None,
    row_categories: list[str] | None = None,
) -> tuple[torch.Tensor | None, dict[str, Any] | None]:
    """Compute per-row gradient multipliers ``sqrt(w_d * S_tot / S_d)`` for scored-token domain-weighted ``H_out``.

    Because ``H_out = sum g g^T`` is quadratic in the sampled-label gradient ``g``, scaling row ``r``
    in domain ``d`` by ``sqrt(w_d * S_tot / S_d)`` gives domain ``d`` exact mass share ``w_d``
    independent of domain assistant-token density while preserving total effective token mass ``S_tot``.
    Returns ``(None, None)`` when no multi-domain ``domain_weights`` metadata applies.
    """
    if domain_weights is None or row_categories is None:
        m_dw, m_cats = load_manifest_domain_weights(text_dir)
        if domain_weights is None:
            domain_weights = m_dw
        if row_categories is None:
            row_categories = m_cats
    if not domain_weights or not row_categories or len(row_categories) < int(n_rows):
        return None, None

    cats = [str(c) for c in row_categories[: int(n_rows)]]
    eff_kl: torch.Tensor | None = None
    if kl_mask is not None:
        km_cpu = kl_mask.detach().cpu().to(torch.bool)
        eff_kl = (km_cpu & valid_mask.detach().cpu().to(torch.bool)) if valid_mask is not None else km_cpu
        tok_active = kl_mask_to_hout_scale(eff_kl)
        if valid_mask is not None:
            tok_active = tok_active * valid_mask.detach().cpu().float()
    elif valid_mask is not None:
        tok_active = valid_mask.detach().cpu().float()
    else:
        tok_active = torch.ones((int(n_rows), int(seq_len)), dtype=torch.float32)

    row_toks = tok_active.sum(dim=1).double()
    dom_toks: dict[str, float] = {}
    for r, d in enumerate(cats):
        dom_toks[d] = dom_toks.get(d, 0.0) + float(row_toks[r].item())
    active_doms = sorted(d for d, s in dom_toks.items() if s > 0.0)
    if len(active_doms) < 2:
        return None, None

    norm_w = resolve_active_domain_weights(active_doms, domain_weights)
    s_tot = sum(dom_toks[d] for d in active_doms)
    alpha_by_dom: dict[str, float] = {}
    for d in active_doms:
        alpha_by_dom[d] = math.sqrt((norm_w[d] * s_tot) / dom_toks[d])

    # If already uniform within float tolerance (all scales == 1.0), still return exact scales when weights are declared
    # so manifest signature matches deterministic weighting behavior.
    scales = torch.tensor([alpha_by_dom.get(c, 0.0) for c in cats], dtype=torch.float32)
    summary = {
        "domain_weights": {d: round(norm_w[d], 8) for d in active_doms},
        "domain_scored_tokens": {d: int(round(dom_toks[d])) for d in active_doms},
        "domain_grad_scales": {d: round(alpha_by_dom[d], 8) for d in active_doms},
        "sha256": hout_domain_scales_sha256(scales),
    }
    return scales, summary


def find_assistant_token_spans(
    msgs: list[dict[str, Any]],
    tok: Any,
    full_str: str,
    full_ids: list[int],
    *,
    enable_thinking: bool | None = None,
    tools: list[dict[str, Any]] | None = None,
    min_turn_index: int = 0,
    reasoning_effort: str | None = None,
    preserve_thinking: bool | None = None,
) -> list[tuple[int, int]]:
    """Locate ``[tok_start, tok_end)`` token spans of assistant turns inside ``full_ids``."""
    from fitq.text.ingest import (
        _apply_chat_template_safe,
        _encode_tokens,
        _has_reasoning_trace,
        _merge_leading_system_messages,
        _render_chat_messages,
    )

    orig_n = len(msgs)
    norm_msgs = _merge_leading_system_messages(msgs)
    eff_min_turn = max(0, int(min_turn_index) - (orig_n - len(norm_msgs)))
    want_thinking = _has_reasoning_trace(norm_msgs) if enable_thinking is None else bool(enable_thinking)
    char_spans: list[tuple[int, int]] = []
    n_full = len(full_str)
    cursor = 0

    for i, msg in enumerate(norm_msgs):
        role = str(msg.get("role", "")).strip().lower()
        if role != "assistant" or i < eff_min_turn:
            non_asst = str(msg.get("content", "")).strip()
            if non_asst:
                pos_na = full_str.find(non_asst, cursor)
                if pos_na >= 0:
                    cursor = pos_na + len(non_asst)
            continue
        content = str(msg.get("content", ""))
        content_s = content.strip()
        rc = str(msg.get("reasoning_content", ""))
        rc_s = rc.strip()
        tc_anchor = tool_call_anchor(msg)
        has_tc = bool(msg.get("tool_calls") or msg.get("function_call"))
        if not content_s and not rc_s and not has_tc:
            continue

        anchor = rc if rc_s else (content if content_s else tc_anchor)
        anchor_s = rc_s if rc_s else (content_s if content_s else tc_anchor)
        before_str = (
            _render_chat_messages(
                norm_msgs[:i], tok, enable_thinking=want_thinking, tools=tools,
                reasoning_effort=reasoning_effort, preserve_thinking=preserve_thinking,
            )
            if i > 0
            else ""
        )
        after_str = _render_chat_messages(
            norm_msgs[: i + 1], tok, enable_thinking=want_thinking, tools=tools,
            reasoning_effort=reasoning_effort, preserve_thinking=preserve_thinking,
        )

        c_start: int | None = None
        c_end: int | None = None
        if after_str and full_str.startswith(after_str) and after_str.startswith(before_str):
            c_end = len(after_str)
            gen_str = (
                _apply_chat_template_safe(
                    tok, norm_msgs[:i], add_generation_prompt=True, enable_thinking=want_thinking, tools=tools,
                    reasoning_effort=reasoning_effort, preserve_thinking=preserve_thinking,
                )
                if i > 0
                else None
            )
            if gen_str is not None and after_str.startswith(gen_str) and len(gen_str) < c_end:
                c_start = len(gen_str)
            else:
                if has_tc and not content_s and not rc_s:
                    tc_open = after_str.find("<tool_call>", len(before_str))
                    if tc_open >= len(before_str):
                        c_start = tc_open
                    elif gen_str is not None:
                        lcp = common_prefix_len(gen_str, after_str)
                        if len(before_str) < lcp < c_end:
                            c_start = lcp
                if c_start is None:
                    idx = after_str.find(anchor, len(before_str)) if anchor else -1
                    if idx < 0 and anchor_s and anchor_s != anchor:
                        idx = after_str.find(anchor_s, len(before_str))
                    if idx < 0 and content_s and content_s != anchor_s:
                        idx = after_str.find(content_s, len(before_str))
                    if idx >= len(before_str):
                        c_start = idx
                    elif gen_str is not None:
                        lcp = common_prefix_len(gen_str, after_str)
                        if len(before_str) < lcp < c_end:
                            c_start = lcp
                if c_start is None:
                    c_start = len(before_str)
        else:
            c_start, c_end = locate_fallback_assistant_span(
                full_str,
                norm_msgs,
                i,
                cursor,
                rc=rc,
                rc_s=rc_s,
                content=content,
                content_s=content_s,
                has_tc=has_tc,
                tc_anchor=tc_anchor,
            )

        if c_start is not None and c_end is not None and c_end > c_start:
            char_spans.append((c_start, c_end))
            cursor = max(cursor, c_end)

    tok_spans: list[tuple[int, int]] = []
    n_ids = len(full_ids)
    for c_start, c_end in char_spans:
        p_start = _encode_tokens(tok, full_str[:c_start]) if c_start > 0 else []
        t_start = common_prefix_len(full_ids, p_start)
        if c_end >= n_full:
            t_end = n_ids
        else:
            p_end = _encode_tokens(tok, full_str[:c_end])
            t_end = common_prefix_len(full_ids, p_end)
            if t_end <= t_start:
                t_end = min(n_ids, len(p_end))
        if t_end > t_start:
            tok_spans.append((t_start, t_end))
    return tok_spans




