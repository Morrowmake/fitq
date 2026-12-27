# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Leak-free calibration splitting, streaming BF16 TeacherCache, and exact streaming B0 eval."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any

import torch
import torch.nn.functional as F

from fitq.convert.a8 import a8_block_size_for
from fitq.convert.families import load_arch
from fitq.convert.runner import arch_schedule_info, run_app
from fitq.convert.runtime.compat import mem_get_info
from fitq.convert.shared_experts import attach_peer_shared_experts, estimate_layer_expert_bytes
from fitq.eval import _load_eval_tokens
from fitq.eval_weights import (
    _apply_hx_layer,
    _collect_hx_embed_norm_overrides,
    _collect_hx_final_overrides,
    _hx_host_tables_ctx,
    _input_rht,
    _layer_quant_table_names,
    _weight_in_rotated,
    _with_module_overrides,
)
from fitq.format.container import HxFile
from fitq.heal.kernels import compute_head_logits
from fitq.text import ingest as text_ingest

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def _path_content_fingerprint(p: Path) -> str:
    """Fast content-bound SHA-256 fingerprint for a file or prebuilt/model directory."""
    h = hashlib.sha256()
    rp = Path(p)
    if rp.is_file():
        h.update(b"file:")
        with open(rp, "rb") as f:
            while True:
                buf = f.read(1 << 20)
                if not buf:
                    break
                h.update(buf)
        return h.hexdigest()
    if rp.is_dir():
        h.update(b"dir:")
        known_files = (
            "manifest.json",
            "meta.json",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "tokenizer.model",
            "vocab.json",
            "spiece.model",
            "merges.txt",
            "special_tokens_map.json",
            "chat_template.jinja",
            "model.safetensors.index.json",
            "tokens.pt",
            "kl_mask.pt",
            "score_mask.pt",
            "valid_mask.pt",
        )
        hashed_known = False
        for fname in known_files:
            fp = rp / fname
            if fp.is_file():
                hashed_known = True
                h.update(fname.encode("utf-8") + b"\0")
                with open(fp, "rb") as f:
                    while True:
                        buf = f.read(1 << 20)
                        if not buf:
                            break
                        h.update(buf)
        # Include sorted safetensors names + sizes + head/tail 64 KiB content samples to catch same-size weight swaps
        st_files = sorted(rp.glob("*.safetensors"))
        if st_files:
            for sf in st_files:
                sz = sf.stat().st_size
                h.update(f"st:{sf.name}:{sz}\0".encode("utf-8"))
                with open(sf, "rb") as f:
                    h.update(f.read(65536))
                    if sz > 65536:
                        f.seek(max(0, sz - 65536))
                        h.update(f.read(65536))
        # For non-prebuilt text/jsonl directories (no tokens.pt, no safetensors), hash actual file entries
        if not (rp / "tokens.pt").is_file() and not st_files:
            known_set = set(known_files)
            data_exts = (".jsonl", ".gz", ".txt", ".json", ".parquet")
            extra_files = sorted(
                f for f in rp.rglob("*")
                if f.is_file()
                and f.name not in known_set
                and (not hashed_known or any(f.name.endswith(ext) for ext in data_exts))
            )
            for ef in extra_files:
                rel = ef.relative_to(rp).as_posix()
                sz = ef.stat().st_size
                h.update(f"f:{rel}:{sz}\0".encode("utf-8"))
                with open(ef, "rb") as f:
                    while True:
                        buf = f.read(1 << 20)
                        if not buf:
                            break
                        h.update(buf)
        return h.hexdigest()
    h.update(f"missing:{rp}".encode("utf-8"))
    return h.hexdigest()


def teacher_cache_fingerprint(
    orig_dir: Path,
    train_src: Path,
    val_src: Path,
    *,
    train_rows: int,
    val_rows: int,
    seq_len: int,
    seed: int = 42,
    guard_src: Path | str | None = None,
    guard_rows: int = 28,
) -> str:
    """Content-bound fingerprint invalidating TeacherCache on any model, text, guard, mask, or sizing change."""
    payload: dict[str, Any] = {
        "mask_semantics": _TEACHER_CACHE_MASK_SEMANTICS,
        "orig_fp": _path_content_fingerprint(orig_dir),
        "train_fp": _path_content_fingerprint(train_src),
        "val_fp": _path_content_fingerprint(val_src),
        "train_rows": int(train_rows),
        "val_rows": int(val_rows),
        "seq_len": int(seq_len),
        "seed": int(seed),
    }
    if guard_src is not None:
        payload["guard_fp"] = _path_content_fingerprint(Path(guard_src))
        payload["guard_rows"] = int(guard_rows)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

def _doc_text(obj: dict[str, Any]) -> str:
    if isinstance(obj.get("text"), str):
        return obj["text"]
    msgs = obj.get("messages")
    if isinstance(msgs, list):
        return "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict) and isinstance(m.get("content"), str))
    if isinstance(obj.get("content"), str):
        return obj["content"]
    return ""


def _doc_id(obj: dict[str, Any]) -> str | None:
    for k in ("doc_id", "id", "uid", "record_id"):
        v = obj.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return None


def _shingles13(text: str) -> set[bytes]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < 13:
        return set()
    return {
        hashlib.blake2b(" ".join(words[i : i + 13]).encode("utf-8"), digest_size=8).digest()
        for i in range(0, len(words) - 12)
    }


def prepare_train_val_splits(
    text_path: Path | str | None,
    val_path: Path | str | None,
    work_dir: Path,
    *,
    train_rows: int = 256,
    val_rows: int = 42,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Resolve or build disjoint zero-shingle-overlap ``(train_jsonl, val_jsonl)`` splits."""
    if text_path is not None and val_path is not None:
        tp, vp = Path(text_path), Path(val_path)
        if not tp.exists():
            raise FileNotFoundError(f"train text not found: {tp}")
        if not vp.exists():
            raise FileNotFoundError(f"val text not found: {vp}")
        return tp, vp

    if text_path is None:
        default_spec, _is_bundled = text_ingest.default_calib_source()
        src_p = Path(default_spec)
    else:
        src_p = Path(text_path)

    if not src_p.exists():
        raise FileNotFoundError(f"calibration text not found: {src_p}")

    if val_path is not None:
        vp = Path(val_path)
        if not vp.exists():
            raise FileNotFoundError(f"val text not found: {vp}")
        return src_p, vp

    # Prebuilt calibration dir (tokens.pt): handled directly by build_teacher_cache
    if src_p.is_dir() and (src_p / "tokens.pt").is_file():
        return src_p, src_p

    split_dir = work_dir / "heal_splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    src_tag = _path_content_fingerprint(src_p)[:12]
    tr_out = split_dir / f"train_{src_tag}_tr{train_rows}_va{val_rows}_s{seed}.jsonl.gz"
    va_out = split_dir / f"val_{src_tag}_tr{train_rows}_va{val_rows}_s{seed}.jsonl.gz"
    if tr_out.is_file() and va_out.is_file():
        return tr_out, va_out

    opener = gzip.open if src_p.suffix == ".gz" else open
    by_dom: dict[str, list[str]] = {}
    all_lines: list[str] = []
    with opener(src_p, "rt", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            if src_p.suffix == ".txt":
                raw = json.dumps({"text": s}) + "\n"
                dom = "default"
            else:
                obj = json.loads(s)
                raw = s + "\n"
                dom = str(obj.get("category", obj.get("domain", "default"))).strip() or "default"
            by_dom.setdefault(dom, []).append(raw)
            all_lines.append(raw)

    rng = random.Random(seed)
    doms = sorted(by_dom.keys())
    val_lines: list[str] = []
    val_ids: set[str] = set()
    val_sh: set[bytes] = set()
    pool_by_dom: dict[str, list[str]] = {}
    per_dom_v = max(1, val_rows // max(1, len(doms)))

    for d in doms:
        rows = list(by_dom[d])
        rng.shuffle(rows)
        take_v = min(per_dom_v, max(1, len(rows) // 5)) if len(rows) > 1 else 0
        v_r = rows[:take_v]
        pool_by_dom[d] = rows[take_v:]
        val_lines.extend(v_r)
        for ln in v_r:
            obj = json.loads(ln)
            did = _doc_id(obj)
            if did:
                val_ids.add(did)
            val_sh.update(_shingles13(_doc_text(obj)))
    val_lines = val_lines[:val_rows]

    clean_by_dom: dict[str, list[str]] = {}
    for d in doms:
        kept = []
        for ln in pool_by_dom[d]:
            obj = json.loads(ln)
            did = _doc_id(obj)
            if did and did in val_ids:
                continue
            if val_sh and any(h in val_sh for h in _shingles13(_doc_text(obj))):
                continue
            kept.append(ln)
        clean_by_dom[d] = kept

    train_lines: list[str] = []
    ptrs = {d: 0 for d in doms}
    while len(train_lines) < train_rows:
        moved = False
        for d in doms:
            if len(train_lines) >= train_rows:
                break
            if ptrs[d] < len(clean_by_dom[d]):
                train_lines.append(clean_by_dom[d][ptrs[d]])
                ptrs[d] += 1
                moved = True
        if not moved:
            break
    if not train_lines or not val_lines:
        # Strict disjoint fallback on tiny corpora: NEVER reuse validation lines in training!
        if len(all_lines) < 2:
            raise RuntimeError(
                f"calibration source {src_p} has only {len(all_lines)} document(s); "
                "need >= 2 distinct documents for leak-free train/val healing splits"
            )
        rng.shuffle(all_lines)
        n_v = max(1, min(val_rows, len(all_lines) // 5))
        if n_v >= len(all_lines):
            n_v = 1
        val_lines = all_lines[:n_v]
        v_sh2: set[bytes] = set()
        v_ids2: set[str] = set()
        for ln in val_lines:
            obj = json.loads(ln)
            did = _doc_id(obj)
            if did:
                v_ids2.add(did)
            v_sh2.update(_shingles13(_doc_text(obj)))
        train_lines = [
            ln for ln in all_lines[n_v:]
            if not (
                (_doc_id(json.loads(ln)) in v_ids2 and _doc_id(json.loads(ln)) is not None)
                or (v_sh2 and any(h in v_sh2 for h in _shingles13(_doc_text(json.loads(ln)))))
            )
        ][:train_rows]
        if not train_lines:
            raise RuntimeError(
                f"calibration source {src_p} could not produce any disjoint training rows after removing validation overlap"
            )
    rng.shuffle(train_lines)

    with gzip.open(tr_out, "wt", encoding="utf-8") as ft:
        ft.writelines(train_lines)
    with gzip.open(va_out, "wt", encoding="utf-8") as fv:
        fv.writelines(val_lines)
    return tr_out, va_out


# =============================================================================
# 2. Streaming BF16 TeacherCache (Supports Single-GPU & Multi-GPU Row Sharding)
# =============================================================================
_TEACHER_CACHE_MASK_SEMANTICS = "causal_next_token_v2"


def _load_prebuilt_dir_domains_and_docs(
    calib_dir: Path, n_tot: int
) -> tuple[list[str], list[str]]:
    """Read per-row domain labels and optional doc IDs from a prebuilt calibration directory."""
    doms: list[str] = ["default"] * n_tot
    doc_ids: list[str] = [f"row_{i}" for i in range(n_tot)]
    for name in ("meta.json", "manifest.json"):
        mp = calib_dir / name
        if not mp.is_file():
            continue
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(meta, dict):
            continue
        for k in ("row_domains", "domains", "row_categories"):
            raw = meta.get(k)
            if isinstance(raw, list) and len(raw) >= n_tot:
                doms = [str(x).strip() or "default" for x in raw[:n_tot]]
                break
        if len(set(doms)) <= 1:
            raw_sd = meta.get("row_sub_domains")
            if isinstance(raw_sd, list) and len(raw_sd) >= n_tot:
                sd_vals = [str(x or "").strip() or doms[i] for i, x in enumerate(raw_sd[:n_tot])]
                if len(set(sd_vals)) >= 2:
                    doms = sd_vals
        for k in ("row_doc_ids", "doc_ids", "row_source_ids"):
            raw_d = meta.get(k)
            if isinstance(raw_d, list) and len(raw_d) >= n_tot:
                doc_ids = [str(x).strip() or f"row_{i}" for i, x in enumerate(raw_d[:n_tot])]
                break
        break
    return doms, doc_ids


def _stratified_doc_train_val_indices(
    row_domains: list[str],
    row_doc_ids: list[str],
    row_scored_counts: list[int],
    *,
    train_rows: int,
    val_rows: int,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Deterministically split rows into disjoint train/val sets stratified by domain & doc group."""
    # Exclude rows with 0 scored tokens so padding-only or prompt-only rows never enter train/val
    valid_idxs = [i for i, c in enumerate(row_scored_counts) if int(c) > 0]
    if len(valid_idxs) < 2:
        raise RuntimeError(
            f"Prebuilt calibration directory has only {len(valid_idxs)} row(s) with > 0 scored tokens "
            "(need >= 2 rows for disjoint train/val healing splits)."
        )

    # Group rows strictly by doc_id so slices of the same document NEVER split across train & val
    groups_by_dom: dict[str, list[list[int]]] = {}
    doc_map: dict[str, list[int]] = {}
    for i in valid_idxs:
        did = row_doc_ids[i]
        if did not in doc_map:
            doc_map[did] = []
            groups_by_dom.setdefault(row_domains[i], []).append(doc_map[did])
        doc_map[did].append(i)

    rng = random.Random(int(seed))
    doms = sorted(groups_by_dom.keys())
    n_tot_valid = len(valid_idxs)
    target_val = min(int(val_rows), max(1, n_tot_valid // 5))
    per_dom_v = max(1, target_val // max(1, len(doms)))

    val_idxs: list[int] = []
    train_by_dom: dict[str, list[int]] = {}
    for d in doms:
        d_groups = [list(g) for g in groups_by_dom[d]]
        rng.shuffle(d_groups)
        dom_rows = sum(len(g) for g in d_groups)
        dom_v_cap = min(per_dom_v, max(1, dom_rows // 5)) if len(d_groups) > 1 else 0
        v_d: list[int] = []
        t_d: list[int] = []
        for g in d_groups:
            if dom_v_cap > 0 and len(v_d) < dom_v_cap and len(v_d) + len(g) < dom_rows:
                v_d.extend(g)
            else:
                t_d.extend(g)
        val_idxs.extend(v_d)
        train_by_dom[d] = t_d

    if not val_idxs:
        # Fallback when every individual domain had only 1 doc group: split WHOLE doc groups across domains
        # without ever breaking a doc_id across train and val!
        all_groups = [list(g) for d in doms for g in groups_by_dom[d]]
        if len(all_groups) < 2:
            raise RuntimeError(
                "Prebuilt calibration directory has < 2 distinct doc_ids with scored tokens; "
                "cannot construct a doc-disjoint train/val split."
            )
        rng.shuffle(all_groups)
        v_g: list[int] = []
        t_g: list[int] = []
        for idx_g, g in enumerate(all_groups):
            if idx_g == 0 or (len(v_g) < target_val and idx_g < len(all_groups) - 1):
                v_g.extend(g)
            else:
                t_g.extend(g)
        if not v_g or not t_g:
            raise RuntimeError("Prebuilt calibration directory could not form non-empty doc-disjoint train/val splits.")
        return t_g[: int(train_rows)], v_g[:target_val]

    val_idxs = val_idxs[:target_val]
    val_set = set(val_idxs)
    # Round-robin across domains for balanced train selection
    train_idxs: list[int] = []
    ptrs = {d: 0 for d in doms}
    for d in doms:
        train_by_dom[d] = [i for i in train_by_dom[d] if i not in val_set]
    while len(train_idxs) < int(train_rows):
        moved = False
        for d in doms:
            if len(train_idxs) >= int(train_rows):
                break
            if ptrs[d] < len(train_by_dom[d]):
                train_idxs.append(train_by_dom[d][ptrs[d]])
                ptrs[d] += 1
                moved = True
        if not moved:
            break
    if not train_idxs:
        raise RuntimeError("Prebuilt calibration directory produced 0 training rows after val split.")
    rng.shuffle(train_idxs)
    return train_idxs, val_idxs


def _load_prebuilt_dir_tensors(
    calib_dir: Path,
    *,
    seq_len: int,
    base_rows_only: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, list[str], list[str]]:
    """Load verified tokens, causal next-token score mask, domains, and doc_ids from a prebuilt calib dir."""
    from fitq.budget.fisher_sens import compute_next_token_masks

    man: dict[str, Any] = {}
    mp = calib_dir / "manifest.json"
    if mp.is_file():
        man = text_ingest._verify_prebuilt_calib_dir(calib_dir)
    all_ids = torch.load(calib_dir / "tokens.pt", weights_only=True).to(torch.long)
    if all_ids.ndim != 2:
        raise RuntimeError(f"Expected 2D tokens.pt, got shape {tuple(all_ids.shape)}")
    n_limit = int(all_ids.shape[0])
    if base_rows_only and isinstance(man.get("base_rows"), int) and 0 < int(man["base_rows"]) < n_limit:
        n_limit = int(man["base_rows"])
    all_ids = all_ids[:n_limit, :seq_len].contiguous()
    n_tot, s_len = int(all_ids.shape[0]), int(all_ids.shape[1])
    if s_len < 2:
        raise RuntimeError(f"Expected tokens.pt seq_len >= 2, got {s_len}")

    vm_p = calib_dir / "valid_mask.pt"
    sm_p = (calib_dir / "kl_mask.pt") if (calib_dir / "kl_mask.pt").is_file() else (calib_dir / "score_mask.pt")
    raw_vm = torch.load(vm_p, weights_only=True)[:n_tot, :s_len] if vm_p.is_file() else None
    raw_sm = torch.load(sm_p, weights_only=True)[:n_tot, :s_len] if sm_p.is_file() else None
    if raw_vm is not None and raw_vm.shape != all_ids.shape:
        raise RuntimeError(f"valid_mask.pt shape {tuple(raw_vm.shape)} != tokens.pt {tuple(all_ids.shape)}")
    if raw_sm is not None and raw_sm.shape != all_ids.shape:
        raise RuntimeError(f"score_mask.pt shape {tuple(raw_sm.shape)} != tokens.pt {tuple(all_ids.shape)}")

    all_scored, _vm_full = compute_next_token_masks(
        n_tot, s_len, kl_mask=raw_sm, valid_mask=raw_vm,
    )
    all_scored = all_scored.to(torch.bool).contiguous()
    doms, doc_ids = _load_prebuilt_dir_domains_and_docs(calib_dir, n_tot)
    return all_ids, all_scored, doms, doc_ids


def load_train_val_tokens(
    orig_dir: Path,
    train_src: Path,
    val_src: Path,
    *,
    train_rows: int = 256,
    val_rows: int = 42,
    seq_len: int = 2048,
    trust_remote_code: bool = False,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor, torch.Tensor, list[str]]:
    """Tokenize and mask train + val splits (supports jsonl/txt or prebuilt tokens.pt dirs)."""
    train_is_prebuilt = train_src.is_dir() and (train_src / "tokens.pt").is_file()
    val_is_prebuilt = val_src.is_dir() and (val_src / "tokens.pt").is_file()
    same_src = train_src.resolve() == val_src.resolve()

    if train_is_prebuilt and same_src:
        all_ids, all_scored, doms, doc_ids = _load_prebuilt_dir_tensors(
            train_src, seq_len=seq_len, base_rows_only=True,
        )
        scored_counts = [int(x) for x in all_scored.sum(dim=1).tolist()]
        tr_idx, va_idx = _stratified_doc_train_val_indices(
            doms, doc_ids, scored_counts, train_rows=train_rows, val_rows=val_rows, seed=seed,
        )
        tr_t = torch.tensor(tr_idx, dtype=torch.long)
        va_t = torch.tensor(va_idx, dtype=torch.long)
        tr_ids = all_ids.index_select(0, tr_t).contiguous()
        tr_sm = all_scored.index_select(0, tr_t).contiguous()
        va_ids = all_ids.index_select(0, va_t).contiguous()
        va_sm = all_scored.index_select(0, va_t).contiguous()
        tr_cats = [doms[i] for i in tr_idx]
        va_cats = [doms[i] for i in va_idx]
        if int(tr_sm.sum().item()) <= 0 or int(va_sm.sum().item()) <= 0:
            raise RuntimeError("Prebuilt calibration split has zero scored tokens after causal masking.")
        return tr_ids, tr_sm, tr_cats, va_ids, va_sm, va_cats

    tr_dids_sel: list[str] = []
    if train_is_prebuilt:
        tr_all_ids, tr_all_sm, tr_doms, _tr_dids = _load_prebuilt_dir_tensors(
            train_src, seq_len=seq_len, base_rows_only=True,
        )
        keep_tr = [i for i, c in enumerate(tr_all_sm.sum(dim=1).tolist()) if int(c) > 0][: int(train_rows)]
        if not keep_tr:
            raise RuntimeError(f"Prebuilt train calibration dir {train_src} has 0 rows with scored tokens.")
        tr_t = torch.tensor(keep_tr, dtype=torch.long)
        tr_ids = tr_all_ids.index_select(0, tr_t).contiguous()
        tr_sm = tr_all_sm.index_select(0, tr_t).contiguous()
        tr_cats = [tr_doms[i] for i in keep_tr]
        tr_dids_sel = [_tr_dids[i] for i in keep_tr]
    else:
        tr_ids, _tr_vm, tr_sm, tr_info = _load_eval_tokens(
            [str(train_src)], orig_dir, max_rows=train_rows, seq_len=seq_len,
            score_tokens="auto", trust_remote_code=trust_remote_code,
        )
        tr_cats = list(tr_info["row_categories"])

    va_dids_sel: list[str] = []
    if val_is_prebuilt:
        va_all_ids, va_all_sm, va_doms, _va_dids = _load_prebuilt_dir_tensors(
            val_src, seq_len=seq_len, base_rows_only=True,
        )
        keep_va = [i for i, c in enumerate(va_all_sm.sum(dim=1).tolist()) if int(c) > 0][: int(val_rows)]
        if not keep_va:
            raise RuntimeError(f"Prebuilt val calibration dir {val_src} has 0 rows with scored tokens.")
        va_t = torch.tensor(keep_va, dtype=torch.long)
        va_ids = va_all_ids.index_select(0, va_t).contiguous()
        va_sm = va_all_sm.index_select(0, va_t).contiguous()
        va_cats = [va_doms[i] for i in keep_va]
        va_dids_sel = [_va_dids[i] for i in keep_va]
    else:
        va_ids, _va_vm, va_sm, va_info = _load_eval_tokens(
            [str(val_src)], orig_dir, max_rows=val_rows, seq_len=seq_len,
            score_tokens="auto", trust_remote_code=trust_remote_code,
        )
        va_cats = list(va_info["row_categories"])

    # Cross-source leakage guard: refuse overlapping root doc_ids or identical token rows!
    if tr_dids_sel and va_dids_sel:
        real_tr_dids = {d for d in tr_dids_sel if not d.startswith("row_")}
        real_va_dids = {d for d in va_dids_sel if not d.startswith("row_")}
        shared_dids = real_tr_dids & real_va_dids
        if shared_dids:
            raise RuntimeError(
                f"train/val leakage detected: {len(shared_dids)} shared root doc_id(s) across {train_src} and {val_src}"
            )
    tr_row_hashes = {hashlib.sha256(tr_ids[i].numpy().tobytes()).hexdigest() for i in range(int(tr_ids.shape[0]))}
    va_row_hashes = {hashlib.sha256(va_ids[i].numpy().tobytes()).hexdigest() for i in range(int(va_ids.shape[0]))}
    if tr_row_hashes & va_row_hashes:
        raise RuntimeError(
            f"train/val leakage detected: {len(tr_row_hashes & va_row_hashes)} identical token row(s) shared across "
            f"{train_src} and {val_src}"
        )

    # Align sequence widths if separate train/val sources had different natural seq_len
    if int(tr_ids.shape[1]) != int(va_ids.shape[1]):
        max_s = max(int(tr_ids.shape[1]), int(va_ids.shape[1]))
        if int(tr_ids.shape[1]) < max_s:
            pad_n = max_s - int(tr_ids.shape[1])
            tr_ids = F.pad(tr_ids, (0, pad_n), value=0).contiguous()
            tr_sm = F.pad(tr_sm, (0, pad_n), value=False).contiguous()
        if int(va_ids.shape[1]) < max_s:
            pad_n = max_s - int(va_ids.shape[1])
            va_ids = F.pad(va_ids, (0, pad_n), value=0).contiguous()
            va_sm = F.pad(va_sm, (0, pad_n), value=False).contiguous()

    if int(tr_sm.sum().item()) <= 0 or int(va_sm.sum().item()) <= 0:
        raise RuntimeError("Train/val split has zero scored tokens after causal masking.")
    return tr_ids, tr_sm, tr_cats, va_ids, va_sm, va_cats


def _teacher_ple_cache_bytes() -> int:
    """Per-worker host-table cache cap for TeacherCache passes (override via FITQ_TEACHER_PLE_CACHE_BYTES)."""
    raw = os.environ.get("FITQ_TEACHER_PLE_CACHE_BYTES", "").strip()
    return max(0, int(raw)) if raw else (256 << 20)


def _configure_teacher_expert_offload(arch: Any, device: torch.device, *, teacher_only: bool = False) -> None:
    """Force CPU expert offload on CUDA when one MoE layer's experts exceed the safe VRAM budget.

    ``teacher_only=False`` reserves two-thirds of free VRAM for paths that hold both teacher and quantized
    layers simultaneously (e.g. ``compute_exact_streaming_val_b0``). ``teacher_only=True`` applies to the
    inference-only TeacherCache pass where only one BF16 teacher layer is resident at a time, allowing
    48-64 GiB GPUs to keep ~25 GiB MoE experts resident instead of thrashing CPU RAM/disk offload.
    """
    arch.expert_taps_alloc = False
    if device.type != "cuda" or not getattr(arch, "moe", False):
        return
    ex_b = estimate_layer_expert_bytes(arch)
    if ex_b <= 0:
        return
    try:
        free_b, _ = mem_get_info(device)
    except Exception:
        return
    budget_b = (
        max(int(free_b) // 3, min(int(free_b * 0.60), max(0, int(free_b) - (18 << 30))))
        if teacher_only
        else (int(free_b) // 3)
    )
    if ex_b > budget_b:
        arch.configure_expert_offload(mode="always")


@torch.no_grad()
def compute_teacher_ref_activations_shard(
    orig_dir: Path,
    ids_shard: torch.Tensor,
    sm_shard: torch.Tensor,
    *,
    device: torch.device,
    eval_bs: int = 4,
    rank_label: str = "rank0",
    shared_experts_dir: Path | None = None,
    shared_experts_sig: str | None = None,
) -> tuple[torch.Tensor, dict[int, torch.Tensor], dict[str, Any]]:
    """Run one streaming BF16 teacher pass on a row shard returning ``(ref_final_act, {}, stats)``."""
    t0 = time.time()
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    N_all, S = int(ids_shard.shape[0]), int(ids_shard.shape[1])
    pred_len = S - 1

    arch = load_arch(orig_dir, device=device, dtype=torch.bfloat16, offload_experts="auto")
    _configure_teacher_expert_offload(arch, device, teacher_only=True)
    if (
        shared_experts_dir is not None
        and getattr(arch, "moe", False)
        and getattr(arch, "offload_experts", "auto") != "never"
    ):
        attach_peer_shared_experts(
            arch,
            shared_experts_dir,
            sig=shared_experts_sig,
            sig_seed="heal_tcache",
            max_blobs=2,
        )
    n_layers = int(arch.n_layers)
    D = int(arch.D)
    ple_emb: dict[int, torch.Tensor] = {}

    h_chunks = []
    for r0 in range(0, N_all, eval_bs):
        r1 = min(N_all, r0 + eval_bs)
        h_chunks.append(arch.embed(ids_shard[r0:r1]).cpu())
    h_buf = torch.cat(h_chunks, dim=0).contiguous()
    del h_chunks
    arch.embed_w = arch.embed_w.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sched_info = arch_schedule_info(arch)
    n_apps = len(sched_info.sched)
    read_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="tcache")
    arch.read_pool = read_pool
    try:
        for app_idx, (l, _pass_idx) in enumerate(sched_info.sched):
            raw = arch.read_layer(l, read_pool)
            layer = arch.build_layer(l, raw=raw)
            del raw
            # Bounded per-layer host-table cache (handles Qwen4 PLE, DeepSeekV41 Engram, and HyV4Flash Engram
            # without materializing multi-GiB full-model ple_emb tensors).
            with arch.ple_cache([l], ids_shard, max_bytes=_teacher_ple_cache_bytes()):
                for r0 in range(0, N_all, eval_bs):
                    r1 = min(N_all, r0 + eval_bs)
                    xb = h_buf[r0:r1].to(device, torch.bfloat16)
                    yb = run_app(arch, layer, l, xb, ids_shard[r0:r1], app_idx, sched_info.is_looped)
                    h_buf[r0:r1].copy_(yb.cpu())
                    del xb, yb
            del layer
            if device.type == "cuda" and getattr(arch, "moe", False):
                torch.cuda.empty_cache()
            if (app_idx + 1) % 16 == 0 or app_idx == n_apps - 1:
                print(
                    f"  [TeacherCache {rank_label}] L{l:02d} ({app_idx + 1}/{n_apps}) ({N_all} rows) elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
    finally:
        read_pool.shutdown(wait=True)
        arch.read_pool = None

    ref_parts = []
    for r0 in range(0, N_all, eval_bs):
        r1 = min(N_all, r0 + eval_bs)
        hf = arch.final(h_buf[r0:r1].to(device, torch.bfloat16))[:, :pred_len, :].reshape(-1, D)
        mb = sm_shard[r0:r1].reshape(-1).to(device)
        ref_parts.append(hf[mb].cpu())
        del hf
    del h_buf
    ref_shard = torch.cat(ref_parts, dim=0).contiguous()
    del ref_parts

    peak_vram = (
        round(torch.cuda.max_memory_allocated(device) / float(1 << 30), 3)
        if device.type == "cuda"
        else 0.0
    )
    del arch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ref_shard, ple_emb, {
        "n_layers": n_layers,
        "D": D,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_vram_gib": peak_vram,
    }


def load_guard_val_tokens(
    orig_dir: Path,
    guard_src: Path,
    *,
    guard_rows: int = 28,
    seq_len: int = 2048,
    trust_remote_code: bool = False,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Load stratified general guard validation tokens from a prebuilt dir or raw JSONL/TXT."""
    guard_p = Path(guard_src)
    if text_ingest.is_prebuilt_calib_dir(guard_p):
        all_ids, all_sm, doms, _dids = _load_prebuilt_dir_tensors(guard_p, seq_len=seq_len, base_rows_only=True)
        valid_i = [i for i, c in enumerate(all_sm.sum(dim=1).tolist()) if int(c) > 0]
        if not valid_i:
            raise RuntimeError(f"Guard calibration dir {guard_p} has 0 rows with scored tokens.")
        by_d: dict[str, list[int]] = {}
        for i in valid_i:
            by_d.setdefault(doms[i], []).append(i)
        rng = random.Random(int(seed) + 109)
        for d in by_d:
            rng.shuffle(by_d[d])
        sel: list[int] = []
        ptrs = {d: 0 for d in sorted(by_d)}
        keys = sorted(by_d)
        while len(sel) < min(int(guard_rows), len(valid_i)):
            prog = False
            for d in keys:
                if len(sel) >= int(guard_rows):
                    break
                if ptrs[d] < len(by_d[d]):
                    sel.append(by_d[d][ptrs[d]])
                    ptrs[d] += 1
                    prog = True
            if not prog:
                break
        idx_t = torch.tensor(sel, dtype=torch.long)
        return all_ids.index_select(0, idx_t).contiguous(), all_sm.index_select(0, idx_t).contiguous(), [doms[i] for i in sel]

    g_ids, _g_vm, g_sm, g_info = _load_eval_tokens(
        [str(guard_p)], orig_dir, max_rows=int(guard_rows), seq_len=seq_len,
        score_tokens="auto", trust_remote_code=trust_remote_code,
    )
    if int(g_sm.sum().item()) <= 0:
        raise RuntimeError(f"Guard calibration source {guard_p} has 0 scored tokens.")
    return g_ids, g_sm, list(g_info["row_categories"])


def _align_seq_width(t_ids: torch.Tensor, t_sm: torch.Tensor, target_s: int) -> tuple[torch.Tensor, torch.Tensor]:
    cur_s = int(t_ids.shape[1])
    if cur_s == target_s:
        return t_ids, t_sm
    if cur_s > target_s:
        return t_ids[:, :target_s].contiguous(), t_sm[:, : max(1, target_s - 1)].contiguous()
    pad_n = target_s - cur_s
    return (
        F.pad(t_ids, (0, pad_n), value=0).contiguous(),
        F.pad(t_sm, (0, pad_n), value=False).contiguous(),
    )


def assemble_teacher_cache(
    orig_dir: Path,
    tr_ids: torch.Tensor,
    tr_sm: torch.Tensor,
    tr_cats: list[str],
    va_ids: torch.Tensor,
    va_sm: torch.Tensor,
    va_cats: list[str],
    ref_all: torch.Tensor,
    ple_emb: dict[int, torch.Tensor] | None = None,
    *,
    meta_extra: dict[str, Any],
    guard_ids: torch.Tensor | None = None,
    guard_sm: torch.Tensor | None = None,
    guard_cats: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble standard train/val (+ optional general guard_val) TeacherCache dictionary (zero saved ple_emb)."""
    del ple_emb  # Host-table embeddings are computed on demand per microbatch during healing, never cached here.
    n_tr = int(tr_ids.shape[0])
    n_va = int(va_ids.shape[0])
    n_gu = int(guard_ids.shape[0]) if guard_ids is not None else 0
    tr_tok_n = int(tr_sm.sum().item())
    va_tok_n = int(va_sm.sum().item())
    gu_tok_n = int(guard_sm.sum().item()) if guard_sm is not None else 0
    if int(ref_all.shape[0]) != tr_tok_n + va_tok_n + gu_tok_n:
        raise RuntimeError(f"TeacherCache token count mismatch: {ref_all.shape[0]} != {tr_tok_n + va_tok_n + gu_tok_n}")

    def _row_offs(sm: torch.Tensor) -> list[int]:
        offs = [0]
        for c in sm.sum(dim=1).tolist():
            offs.append(offs[-1] + int(c))
        return offs

    out_cache: dict[str, Any] = {
        "train": {
            "ids": tr_ids,
            "score_mask": tr_sm,
            "row_cats": list(tr_cats),
            "row_tok_offs": _row_offs(tr_sm),
            "ref_final_act": ref_all[:tr_tok_n].contiguous(),
            "ple_emb": {},
        },
        "val": {
            "ids": va_ids,
            "score_mask": va_sm,
            "row_cats": list(va_cats),
            "row_tok_offs": _row_offs(va_sm),
            "ref_final_act": ref_all[tr_tok_n : tr_tok_n + va_tok_n].contiguous(),
            "ple_emb": {},
        },
        "meta": {
            "orig_dir": str(orig_dir),
            "orig_fp": _path_content_fingerprint(orig_dir),
            "seq_len": int(tr_ids.shape[1]),
            "train_rows": n_tr,
            "val_rows": n_va,
            "guard_val_rows": n_gu,
            "train_scored_tokens": tr_tok_n,
            "val_scored_tokens": va_tok_n,
            "guard_val_scored_tokens": gu_tok_n,
            "mask_semantics": _TEACHER_CACHE_MASK_SEMANTICS,
            **meta_extra,
        },
    }
    if guard_ids is not None and guard_sm is not None and n_gu > 0:
        out_cache["guard_val"] = {
            "ids": guard_ids,
            "score_mask": guard_sm,
            "row_cats": list(guard_cats or ["general"] * n_gu),
            "row_tok_offs": _row_offs(guard_sm),
            "ref_final_act": ref_all[tr_tok_n + va_tok_n :].contiguous(),
            "ple_emb": {},
        }
    return out_cache


def teacher_cache_meta_path(cache_path: Path) -> Path:
    """Return the lightweight JSON sidecar path alongside a ``teacher_cache_*.pt`` file."""
    return cache_path.with_name(cache_path.name + ".meta.json")


def load_teacher_cache(cache_path: Path) -> dict[str, Any]:
    """Load a TeacherCache using read-only ``mmap=True`` when supported (shares pages across multi-GPU ranks)."""
    try:
        return torch.load(cache_path, weights_only=False, mmap=True)
    except (TypeError, RuntimeError):
        return torch.load(cache_path, weights_only=False)


def save_teacher_cache(cache_obj: dict[str, Any], cache_path: Path) -> Path:
    """Atomically write ``cache_path`` plus its tiny ``<cache>.meta.json`` sidecar."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
    torch.save(cache_obj, tmp)
    os.replace(tmp, cache_path)
    st = cache_path.stat()
    tr_obj = cache_obj.get("train")
    train_sl = int(tr_obj["ids"].shape[1]) if (isinstance(tr_obj, dict) and "ids" in tr_obj) else None
    meta_doc = {
        "meta": dict(cache_obj.get("meta") or {}),
        "has_guard_val": bool("guard_val" in cache_obj),
        "train_seq_len": train_sl,
        "cache_size_bytes": int(st.st_size),
        "cache_mtime_ns": int(st.st_mtime_ns),
    }
    meta_p = teacher_cache_meta_path(cache_path)
    meta_tmp = meta_p.with_name(f"{meta_p.name}.{os.getpid()}.tmp")
    meta_tmp.write_text(json.dumps(meta_doc, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(meta_tmp, meta_p)
    return meta_p


def _validate_teacher_cache_meta(
    meta: Any,
    *,
    has_guard_val: bool,
    train_seq_len: int | None,
    expected_fingerprint: str | None = None,
    expected_orig_dir: Path | None = None,
    expected_seq_len: int | None = None,
    expected_train_rows: int | None = None,
    expected_val_rows: int | None = None,
    expected_guard_path: Path | str | None = None,
    expected_guard_rows: int | None = None,
) -> bool:
    if not (isinstance(meta, dict) and meta.get("mask_semantics") == _TEACHER_CACHE_MASK_SEMANTICS):
        return False
    if expected_orig_dir is not None and meta.get("orig_fp") != _path_content_fingerprint(expected_orig_dir):
        return False
    if expected_fingerprint is not None and meta.get("fingerprint") != expected_fingerprint:
        return False
    if expected_seq_len is not None:
        req_sl = meta.get("requested_seq_len")
        if req_sl is not None:
            if int(req_sl) != int(expected_seq_len):
                return False
        elif train_seq_len is not None and int(train_seq_len) != int(expected_seq_len):
            return False
    if expected_train_rows is not None and meta.get("requested_train_rows") is not None:
        if int(meta["requested_train_rows"]) != int(expected_train_rows):
            return False
    if expected_val_rows is not None and meta.get("requested_val_rows") is not None:
        if int(meta["requested_val_rows"]) != int(expected_val_rows):
            return False
    if expected_guard_path is not None:
        if not has_guard_val:
            return False
        if meta.get("guard_fp") != _path_content_fingerprint(Path(expected_guard_path)):
            return False
        if expected_guard_rows is not None and meta.get("requested_guard_rows") is not None:
            if int(meta["requested_guard_rows"]) != int(expected_guard_rows):
                return False
    return True


def teacher_cache_is_current(
    cache_path: Path,
    *,
    expected_fingerprint: str | None = None,
    expected_orig_dir: Path | None = None,
    expected_seq_len: int | None = None,
    expected_train_rows: int | None = None,
    expected_val_rows: int | None = None,
    expected_guard_path: Path | str | None = None,
    expected_guard_rows: int | None = None,
) -> bool:
    """Return True iff ``cache_path`` exists, carries current causal mask semantics, and matches model/fingerprint.

    Reads the 1 KB ``<cache_path>.meta.json`` sidecar when present and stat-matched (avoiding a multi-GB
    ``torch.load`` double-load), falling back cleanly to ``load_teacher_cache`` for legacy sidecar-less files.
    """
    if not cache_path.is_file():
        return False
    meta_p = teacher_cache_meta_path(cache_path)
    if meta_p.is_file():
        try:
            st = cache_path.stat()
            sdoc = json.loads(meta_p.read_text(encoding="utf-8"))
            if (
                isinstance(sdoc, dict)
                and int(sdoc.get("cache_size_bytes", -1)) == int(st.st_size)
                and int(sdoc.get("cache_mtime_ns", -1)) == int(st.st_mtime_ns)
            ):
                return _validate_teacher_cache_meta(
                    sdoc.get("meta"),
                    has_guard_val=bool(sdoc.get("has_guard_val", False)),
                    train_seq_len=sdoc.get("train_seq_len"),
                    expected_fingerprint=expected_fingerprint,
                    expected_orig_dir=expected_orig_dir,
                    expected_seq_len=expected_seq_len,
                    expected_train_rows=expected_train_rows,
                    expected_val_rows=expected_val_rows,
                    expected_guard_path=expected_guard_path,
                    expected_guard_rows=expected_guard_rows,
                )
        except Exception:
            pass
    try:
        obj = load_teacher_cache(cache_path)
    except Exception:
        return False
    if not isinstance(obj, dict):
        return False
    tr_obj = obj.get("train")
    train_sl = int(tr_obj["ids"].shape[1]) if (isinstance(tr_obj, dict) and "ids" in tr_obj) else None
    return _validate_teacher_cache_meta(
        obj.get("meta"),
        has_guard_val=bool("guard_val" in obj),
        train_seq_len=train_sl,
        expected_fingerprint=expected_fingerprint,
        expected_orig_dir=expected_orig_dir,
        expected_seq_len=expected_seq_len,
        expected_train_rows=expected_train_rows,
        expected_val_rows=expected_val_rows,
        expected_guard_path=expected_guard_path,
        expected_guard_rows=expected_guard_rows,
    )


def build_teacher_cache(
    orig_dir: Path,
    train_src: Path,
    val_src: Path,
    cache_path: Path | None,
    *,
    device: torch.device,
    train_rows: int = 256,
    val_rows: int = 42,
    seq_len: int = 2048,
    eval_bs: int = 4,
    trust_remote_code: bool = False,
    seed: int = 42,
    guard_src: Path | None = None,
    guard_rows: int = 28,
) -> dict[str, Any]:
    """Build or reuse a streaming BF16 TeacherCache on 1 GPU (invalidating on any model/text/mask/size drift)."""
    want_fp = teacher_cache_fingerprint(
        orig_dir, train_src, val_src,
        train_rows=train_rows, val_rows=val_rows, seq_len=seq_len, seed=seed,
        guard_src=guard_src, guard_rows=guard_rows,
    )
    if cache_path is not None and cache_path.is_file():
        if teacher_cache_is_current(cache_path, expected_fingerprint=want_fp):
            print(f"[TeacherCache] Reusing verified cache: {cache_path}", flush=True)
            return load_teacher_cache(cache_path)
        print(
            f"[TeacherCache] Rebuilding stale/mismatched cache ({cache_path.name}): fingerprint or mask semantics changed",
            flush=True,
        )

    tr_ids, tr_sm, tr_cats, va_ids, va_sm, va_cats = load_train_val_tokens(
        orig_dir, train_src, val_src,
        train_rows=train_rows, val_rows=val_rows, seq_len=seq_len,
        trust_remote_code=trust_remote_code, seed=seed,
    )
    gu_ids = gu_sm = gu_cats = None
    if guard_src is not None:
        gu_ids, gu_sm, gu_cats = load_guard_val_tokens(
            orig_dir, Path(guard_src), guard_rows=guard_rows, seq_len=seq_len,
            trust_remote_code=trust_remote_code, seed=seed,
        )
        max_s = max(int(tr_ids.shape[1]), int(va_ids.shape[1]), int(gu_ids.shape[1]))
        tr_ids, tr_sm = _align_seq_width(tr_ids, tr_sm, max_s)
        va_ids, va_sm = _align_seq_width(va_ids, va_sm, max_s)
        gu_ids, gu_sm = _align_seq_width(gu_ids, gu_sm, max_s)
        all_ids = torch.cat([tr_ids, va_ids, gu_ids], dim=0).contiguous()
        all_sm = torch.cat([tr_sm, va_sm, gu_sm], dim=0).contiguous()
    else:
        all_ids = torch.cat([tr_ids, va_ids], dim=0).contiguous()
        all_sm = torch.cat([tr_sm, va_sm], dim=0).contiguous()
    ref_all, _ple_emb, st = compute_teacher_ref_activations_shard(
        orig_dir, all_ids, all_sm, device=device, eval_bs=eval_bs, rank_label="1-gpu",
    )
    st_meta = dict(st)
    st_meta["fingerprint"] = want_fp
    st_meta["requested_train_rows"] = int(train_rows)
    st_meta["requested_val_rows"] = int(val_rows)
    st_meta["requested_seq_len"] = int(seq_len)
    st_meta["requested_guard_rows"] = int(guard_rows) if guard_src is not None else 0
    if guard_src is not None:
        st_meta["guard_fp"] = _path_content_fingerprint(Path(guard_src))
    cache_obj = assemble_teacher_cache(
        orig_dir, tr_ids, tr_sm, tr_cats, va_ids, va_sm, va_cats, ref_all, None,
        meta_extra=st_meta, guard_ids=gu_ids, guard_sm=gu_sm, guard_cats=gu_cats,
    )
    if cache_path is not None:
        save_teacher_cache(cache_obj, cache_path)
    return cache_obj


# =============================================================================
# 3. Adaptive VRAM Planner (Auto-Sizes 64 GB Speed vs 24 GB Consumer Offload)


@torch.no_grad()
def compute_exact_streaming_val_b0(
    orig_dir: Path,
    quant_path: Path,
    val_cache: dict[str, Any],
    *,
    device: torch.device,
    eval_bs: int = 4,
    logit_chunk: int = 512,
) -> dict[str, Any]:
    """Exact layer-by-layer streaming ``fitq.eval``-equivalent B0 KL on ``val_cache`` (Control C)."""
    t0 = time.time()
    ids = val_cache["ids"]
    sm = val_cache["score_mask"]
    ref_act = val_cache["ref_final_act"]
    N, S = int(ids.shape[0]), int(ids.shape[1])
    pred_len = S - 1

    arch = load_arch(orig_dir, device=device, dtype=torch.bfloat16, offload_experts="auto")
    _configure_teacher_expert_offload(arch, device)
    sched_info = arch_schedule_info(arch)
    with HxFile(quant_path, device=device) as hx:
        a8_blk = a8_block_size_for(hx.meta.get("snapshot", "2.0"), hx.meta)
        lin_names = hx.linear_names()
        emb_tn = lin_names.get((-1, "embed_tokens"))
        if emb_tn is None:
            for cand_emb in (
                getattr(getattr(arch, "st", None), "embedding_name", None),
                getattr(arch, "embed_name", None),
                getattr(getattr(hx, "names", None), "embedding", None),
            ):
                if cand_emb and cand_emb in hx.tensors and cand_emb not in getattr(hx, "skipped", ()):
                    emb_tn = cand_emb
                    break
        if emb_tn is not None and emb_tn in hx.tensors:
            arch.embed_w = hx.weight(emb_tn).to(device=device, dtype=torch.bfloat16)
        q_embed_w_cpu = arch.embed_w.cpu()
        en_ov = _collect_hx_embed_norm_overrides(arch, hx)
        h_chunks = []
        with _with_module_overrides(en_ov):
            for r0 in range(0, N, eval_bs):
                h_chunks.append(arch.embed(ids[r0 : min(N, r0 + eval_bs)]).cpu())
        h_buf = torch.cat(h_chunks, dim=0).contiguous()
        del h_chunks
        arch.embed_w = q_embed_w_cpu

        read_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="b0ref")
        arch.read_pool = read_pool
        try:
            for app_idx, (l, _pass_idx) in enumerate(sched_info.sched):
                raw = arch.read_layer(l, read_pool)
                layer = arch.build_layer(l, raw=raw)
                del raw
                _apply_hx_layer(arch, layer, l, hx, lin_names, activation="a8")
                has_hx_tbl = bool(_layer_quant_table_names(arch, hx, l))
                if has_hx_tbl:
                    with _hx_host_tables_ctx(arch, hx, l, (ids,), dtype=torch.bfloat16):
                        for r0 in range(0, N, eval_bs):
                            r1 = min(N, r0 + eval_bs)
                            xb = h_buf[r0:r1].to(device, torch.bfloat16)
                            yb = run_app(arch, layer, l, xb, ids[r0:r1], app_idx, sched_info.is_looped)
                            h_buf[r0:r1].copy_(yb.cpu())
                            del xb, yb
                else:
                    with arch.ple_cache([l], ids, max_bytes=_teacher_ple_cache_bytes()):
                        for r0 in range(0, N, eval_bs):
                            r1 = min(N, r0 + eval_bs)
                            xb = h_buf[r0:r1].to(device, torch.bfloat16)
                            yb = run_app(arch, layer, l, xb, ids[r0:r1], app_idx, sched_info.is_looped)
                            h_buf[r0:r1].copy_(yb.cpu())
                            del xb, yb
                ex_tmp = arch.experts(layer)
                if ex_tmp is not None:
                    ex_tmp.__dict__.pop("forward", None)
                del ex_tmp, layer
        finally:
            read_pool.shutdown(wait=True)
            arch.read_pool = None

        fin_ov = _collect_hx_final_overrides(arch, hx)
        q_parts = []
        with _with_module_overrides(fin_ov):
            for r0 in range(0, N, eval_bs):
                r1 = min(N, r0 + eval_bs)
                hf = arch.final(h_buf[r0:r1].to(device, torch.bfloat16))[:, :pred_len, :].reshape(-1, arch.D)
                mb = sm[r0:r1].reshape(-1).to(device)
                q_parts.append(hf[mb].cpu())
                del hf
        q_act = torch.cat(q_parts, dim=0).contiguous()
        del h_buf, q_parts

        orig_head = arch.head_weight().to(device, torch.bfloat16)
        is_tied = bool(getattr(arch, "tied", False))
        head_tn = lin_names.get((-1, "lm_head"))
        if head_tn is None and hasattr(arch, "st") and arch.st.head_name in hx.tensors:
            head_tn = arch.st.head_name
        if head_tn is None and getattr(arch, "head_name", None) in hx.tensors:
            head_tn = arch.head_name
        if head_tn is not None and head_tn not in hx.tensors:
            head_tn = None

        if head_tn is not None:
            head_u = _input_rht(hx, head_tn, device)
            if head_u is not None:
                q_hf32 = _weight_in_rotated(hx, head_tn).to(device, torch.float32)
                q_hi = q_hf32.to(torch.bfloat16).contiguous()
                q_lo = (q_hf32 - q_hi.float()).to(torch.bfloat16).contiguous()
                del q_hf32
            else:
                q_hi = hx.weight(head_tn).to(device, torch.bfloat16).contiguous()
                q_lo = None
        elif is_tied:
            head_u = None
            q_hi = q_embed_w_cpu.to(device, torch.bfloat16).contiguous()
            q_lo = None
        else:
            head_u = None
            q_hi = orig_head
            q_lo = None

        n_tok = int(q_act.shape[0])
        kl_sum = 0.0
        for c0 in range(0, n_tok, logit_chunk):
            c1 = min(n_tok, c0 + logit_chunk)
            ra = ref_act[c0:c1].to(device, torch.bfloat16)
            qa = q_act[c0:c1].to(device, torch.bfloat16)
            ol = arch.logits(ra, orig_head).float()
            ql = compute_head_logits(
                qa,
                arch=arch,
                q_head_hi=q_hi,
                head_u=head_u,
                a8_block_size=a8_blk,
                q_head_lo=q_lo,
            )
            lp_o = F.log_softmax(ol, dim=-1)
            lp_q = F.log_softmax(ql, dim=-1)
            fkl = (lp_o.exp() * (lp_o - lp_q)).sum(dim=-1)
            if not bool(torch.isfinite(fkl).all().item()):
                raise RuntimeError("Non-finite fwd_kl in compute_exact_streaming_val_b0")
            kl_sum += float(fkl.clamp_min(0.0).sum().item())
        del orig_head, q_hi, q_lo
    del arch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"overall_kl": round(kl_sum / max(1, n_tok), 6), "n_tokens": n_tok, "elapsed_s": round(time.time() - t0, 2)}

