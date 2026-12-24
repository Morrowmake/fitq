# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Fast CPU joint calibration blend for FITQ 2.0 personalised conversion.

Mixes up to ``blend_frac`` (default 25%, scaled smoothly by distinct-session reliability) of
project-stratified personal calibration rows into the general base calibration pool while
preserving:
  - exact balance across all general calibration domains,
  - all MoE extra coverage rows (appended after base rows), and
  - all long-context rows (``tokens_long.pt`` / ``valid_mask_long.pt``).

Both ``hout`` (H_out) and ``convert`` (H_in) then read this exact same joint calibration directory,
avoiding Hessian cross-term mismatch on both MoE and Dense models.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
from typing import Any

from fitq.convert.runtime.atomic import atomic_write_json

DEFAULT_PERSONAL_BLEND_FRAC: float = 0.25
MIN_FULL_SESSIONS: int = 32
PRIOR_SESSIONS: float = 8.0
MIN_FULL_TOKENS: int = 32768
PRIOR_TOKENS: float = 8192.0


def personal_manifest_reliability(man: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Compute evidence reliability ``r in [0, 1]`` from a personal calibration ``manifest.json``."""
    n_rows = int(man.get("base_rows") or man.get("rows") or 0)
    n_sessions: int | None = None
    for k in ("distinct_sessions", "base_distinct_sessions"):
        v = man.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and int(v) > 0:
            n_sessions = int(v)
            break
    n_eff = n_sessions if n_sessions is not None else n_rows
    n_toks = int(man.get("kl_scored_tokens") or man.get("active_tokens") or man.get("base_active_tokens") or 0)
    if n_rows <= 0 or n_toks <= 0:
        return 0.0, {"rows": n_rows, "distinct_sessions": n_sessions, "tokens": n_toks, "reliability": 0.0}
    r_cnt = 1.0 if n_eff >= MIN_FULL_SESSIONS else float(n_eff) / float(n_eff + PRIOR_SESSIONS)
    r_tok = 1.0 if n_toks >= MIN_FULL_TOKENS else float(n_toks) / float(n_toks + PRIOR_TOKENS)
    rel = min(r_cnt, r_tok)
    return rel, {"rows": n_rows, "distinct_sessions": n_sessions, "tokens": n_toks, "reliability": round(rel, 6)}


def _stratified_select_indices(groups: list[str], count: int, rng: random.Random) -> list[int]:
    """Select ``count`` indices stratified evenly across ``groups`` (deterministic via ``rng``)."""
    n = len(groups)
    if count <= 0 or n == 0:
        return []
    if count >= n:
        return list(range(n))
    by_g: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[str(g or "default")].append(i)
    for g in by_g:
        rng.shuffle(by_g[g])
    keys = sorted(by_g.keys())
    out: list[int] = []
    pos = {k: 0 for k in keys}
    while len(out) < count:
        progressed = False
        for k in keys:
            if len(out) >= count:
                break
            if pos[k] < len(by_g[k]):
                out.append(by_g[k][pos[k]])
                pos[k] += 1
                progressed = True
        if not progressed:
            break
    out.sort()
    return out


def _align_tensor_seq(t: Any, target_seq: int, pad_val: int | bool) -> Any:
    """Truncate or right-pad a 2D ``[N, S]`` tensor to ``target_seq``."""
    import torch

    cur = int(t.shape[1])
    if cur == target_seq:
        return t
    if cur > target_seq:
        return t[:, :target_seq].contiguous()
    pad = torch.full((int(t.shape[0]), target_seq - cur), pad_val, dtype=t.dtype)
    return torch.cat([t, pad], dim=1).contiguous()


def _copy_general_dir(general_dir: Path, out_dir: Path, extra_meta: dict[str, Any]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("tokens.pt", "kl_mask.pt", "valid_mask.pt", "tokens_long.pt", "valid_mask_long.pt"):
        src = general_dir / fn
        if src.is_file():
            shutil.copy2(src, out_dir / fn)
    man = json.loads((general_dir / "manifest.json").read_text(encoding="utf-8"))
    man["personal_blend"] = extra_meta
    atomic_write_json(out_dir / "manifest.json", man, indent=2, sort_keys=True, trailing_newline=True)
    return man


def blend_personal_calib_dir(
    general_dir: Path | str,
    personal_dir: Path | str,
    out_dir: Path | str,
    *,
    blend_frac: float = DEFAULT_PERSONAL_BLEND_FRAC,
    seed: int = 42,
) -> dict[str, Any]:
    """Blend up to ``blend_frac`` personal base rows into ``general_dir`` and write verified ``out_dir``."""
    import torch

    gen_p = Path(general_dir)
    pers_p = Path(personal_dir)
    out_p = Path(out_dir)
    if not (gen_p / "manifest.json").is_file() or not (gen_p / "tokens.pt").is_file():
        raise ValueError(f"general calibration dir invalid: {gen_p}")
    if not (pers_p / "manifest.json").is_file() or not (pers_p / "tokens.pt").is_file():
        raise ValueError(f"personal calibration dir invalid: {pers_p}")

    gen_man = json.loads((gen_p / "manifest.json").read_text(encoding="utf-8"))
    pers_man = json.loads((pers_p / "manifest.json").read_text(encoding="utf-8"))
    rel, rel_meta = personal_manifest_reliability(pers_man)

    gen_ids = torch.load(gen_p / "tokens.pt", map_location="cpu", weights_only=True)
    pers_ids = torch.load(pers_p / "tokens.pt", map_location="cpu", weights_only=True)
    gen_ids_sha = (
        ((gen_man.get("files") or {}).get("tokens.pt") or {}).get("ids_sha256")
        or hashlib.sha256(gen_ids.numpy().tobytes()).hexdigest()
    )
    pers_ids_sha = (
        ((pers_man.get("files") or {}).get("tokens.pt") or {}).get("ids_sha256")
        or hashlib.sha256(pers_ids.numpy().tobytes()).hexdigest()
    )
    n_gen_total, seq_len = int(gen_ids.shape[0]), int(gen_ids.shape[1])
    n_gen_base = min(n_gen_total, int(gen_man.get("base_rows") or n_gen_total))
    n_pers_avail = int(pers_ids.shape[0])

    eff_frac = max(0.0, min(0.5, float(blend_frac))) * rel
    k_pers = min(n_pers_avail, int(round(eff_frac * n_gen_base)))
    k_gen = max(1, n_gen_base - k_pers) if n_gen_base > 0 else 0
    if k_pers <= 0 or k_gen <= 0:
        return _copy_general_dir(gen_p, out_p, {
            "blend_frac_requested": float(blend_frac),
            "blend_frac_effective": 0.0,
            "personal_rows": 0,
            "general_base_rows": n_gen_base,
            "general_ids_sha256": str(gen_ids_sha),
            "personal_ids_sha256": str(pers_ids_sha),
            **rel_meta,
        })

    rng = random.Random(int(seed) + 7919)
    gen_cats = list(gen_man.get("row_categories") or ["general"] * n_gen_total)
    gen_sds = list(gen_man.get("row_sub_domains") or [None] * n_gen_total)
    gen_sls = list(gen_man.get("row_sub_langs") or [None] * n_gen_total)
    gen_dids = list(gen_man.get("row_doc_ids") or [f"gen_{i}" for i in range(n_gen_total)])
    gen_unb = list(gen_man.get("row_is_unbroken") or [True] * n_gen_total)
    gen_rlens = list(gen_man.get("row_lengths") or [seq_len] * n_gen_total)

    pers_sds = list(pers_man.get("row_sub_domains") or [None] * n_pers_avail)
    pers_cats = list(pers_man.get("row_categories") or ["personal"] * n_pers_avail)
    pers_sls = list(pers_man.get("row_sub_langs") or [None] * n_pers_avail)
    pers_dids = list(pers_man.get("row_doc_ids") or [f"pers_{i}" for i in range(n_pers_avail)])
    pers_unb = list(pers_man.get("row_is_unbroken") or [True] * n_pers_avail)
    pers_rlens = list(pers_man.get("row_lengths") or [int(pers_ids.shape[1])] * n_pers_avail)

    keep_gen_idx = _stratified_select_indices(gen_cats[:n_gen_base], k_gen, rng)
    pers_groups = [str(pers_sds[i] or pers_cats[i] or "personal") for i in range(n_pers_avail)]
    take_pers_idx = _stratified_select_indices(pers_groups, k_pers, rng)
    extra_gen_idx = list(range(n_gen_base, n_gen_total))

    def _load_opt_bool(d: Path, fn: str, shape: tuple[int, int]) -> Any:
        p = d / fn
        if p.is_file():
            return torch.load(p, map_location="cpu", weights_only=True).to(torch.bool)
        return torch.ones(shape, dtype=torch.bool)

    gen_km = _load_opt_bool(gen_p, "kl_mask.pt", (n_gen_total, seq_len))
    gen_vm = _load_opt_bool(gen_p, "valid_mask.pt", (n_gen_total, seq_len)) if (gen_p / "valid_mask.pt").is_file() else None
    pers_km = _align_tensor_seq(_load_opt_bool(pers_p, "kl_mask.pt", tuple(pers_ids.shape)), seq_len, False)
    pers_vm = _align_tensor_seq(
        _load_opt_bool(pers_p, "valid_mask.pt", tuple(pers_ids.shape)), seq_len, False
    ) if (pers_p / "valid_mask.pt").is_file() else _align_tensor_seq(torch.ones(pers_ids.shape, dtype=torch.bool), seq_len, False)
    raw_eos = (gen_man.get("tokenizer") or {}).get("eos_token_id")
    if isinstance(raw_eos, (list, tuple)):
        raw_eos = next((x for x in raw_eos if isinstance(x, int) and not isinstance(x, bool)), None)
    pad_id = int(raw_eos) if raw_eos is not None else 0
    pers_ids_a = _align_tensor_seq(pers_ids, seq_len, pad_id)

    idx_g_t = torch.tensor(keep_gen_idx, dtype=torch.long)
    idx_p_t = torch.tensor(take_pers_idx, dtype=torch.long)
    idx_e_t = torch.tensor(extra_gen_idx, dtype=torch.long) if extra_gen_idx else None

    parts_ids = [gen_ids.index_select(0, idx_g_t), pers_ids_a.index_select(0, idx_p_t)]
    parts_km = [gen_km.index_select(0, idx_g_t), pers_km.index_select(0, idx_p_t)]
    if idx_e_t is not None:
        parts_ids.append(gen_ids.index_select(0, idx_e_t))
        parts_km.append(gen_km.index_select(0, idx_e_t))

    out_ids = torch.cat(parts_ids, dim=0).contiguous()
    out_km = torch.cat(parts_km, dim=0).contiguous()
    out_vm = None
    if gen_vm is not None:
        parts_vm = [gen_vm.index_select(0, idx_g_t), pers_vm.index_select(0, idx_p_t)]
        if idx_e_t is not None:
            parts_vm.append(gen_vm.index_select(0, idx_e_t))
        out_vm = torch.cat(parts_vm, dim=0).contiguous()
        out_km = (out_km & out_vm).contiguous()

    out_p.mkdir(parents=True, exist_ok=True)
    torch.save(out_ids, out_p / "tokens.pt")
    torch.save(out_km, out_p / "kl_mask.pt")
    if out_vm is not None:
        torch.save(out_vm, out_p / "valid_mask.pt")
    for lfn in ("tokens_long.pt", "valid_mask_long.pt"):
        if (gen_p / lfn).is_file():
            shutil.copy2(gen_p / lfn, out_p / lfn)

    def _pick(gl: list[Any], pl: list[Any]) -> list[Any]:
        return [gl[i] for i in keep_gen_idx] + [pl[i] for i in take_pers_idx] + [gl[i] for i in extra_gen_idx]

    out_cats = (
        [gen_cats[i] for i in keep_gen_idx]
        + ["personal" for _ in take_pers_idx]
        + [gen_cats[i] for i in extra_gen_idx]
    )
    out_sds = _pick(gen_sds, pers_sds)
    out_sls = _pick(gen_sls, pers_sls)
    out_dids = _pick(gen_dids, pers_dids)
    out_unb = _pick(gen_unb, pers_unb)
    out_rlens = [min(seq_len, int(x)) for x in _pick(gen_rlens, pers_rlens)]

    new_base = len(keep_gen_idx) + len(take_pers_idx)
    new_total = int(out_ids.shape[0])
    man = dict(gen_man)
    man["rows"] = new_total
    man["base_rows"] = new_base
    man["extra_coverage_rows"] = new_total - new_base
    man["row_categories"] = out_cats
    man["row_sub_domains"] = out_sds
    man["row_sub_langs"] = out_sls
    man["row_doc_ids"] = out_dids
    man["row_is_unbroken"] = out_unb
    man["row_lengths"] = out_rlens
    man["base_unbroken_rows"] = sum(1 for u in out_unb[:new_base] if u)
    man["base_stitched_rows"] = new_base - man["base_unbroken_rows"]
    man["unbroken_rows"] = sum(1 for u in out_unb if u)
    man["stitched_rows"] = new_total - man["unbroken_rows"]
    man["active_tokens"] = int(sum(out_rlens))
    targets = out_km[:, 1:].sum(dim=1)
    man["kl_mask_tokens"] = int(out_km.sum().item())
    man["kl_scored_tokens"] = int(targets.sum().item())
    man["zero_target_rows"] = int((targets == 0).sum().item())
    man["kl_total_tokens"] = man["active_tokens"]
    man["kl_scored_fraction"] = round(man["kl_scored_tokens"] / max(1, man["kl_total_tokens"]), 6)
    man["base_active_tokens"] = int(sum(out_rlens[:new_base]))

    cat_counts: dict[str, int] = {}
    for c in out_cats:
        cat_counts[c] = cat_counts.get(c, 0) + 1
    man["categories"] = dict(sorted(cat_counts.items()))
    if any(sd is not None for sd in out_sds):
        sd_counts: dict[str, int] = {}
        for sd in out_sds:
            if sd is not None:
                sd_counts[sd] = sd_counts.get(sd, 0) + 1
        man["sub_domains"] = dict(sorted(sd_counts.items()))

    gen_dw = gen_man.get("domain_weights")
    if isinstance(gen_dw, dict) and gen_dw:
        pers_share = float(len(take_pers_idx)) / float(max(1, new_base))
        gen_only = {str(k): float(v) for k, v in gen_dw.items() if str(k) != "personal"}
        gen_tot = sum(gen_only.values())
        if gen_tot > 0.0:
            blended_dw = {k: (v / gen_tot) * (1.0 - pers_share) for k, v in gen_only.items()}
        else:
            gen_doms = sorted({str(c) for c in out_cats if str(c) != "personal"})
            u = (1.0 - pers_share) / float(max(1, len(gen_doms)))
            blended_dw = {d: u for d in gen_doms}
        blended_dw["personal"] = pers_share
        man["domain_weights"] = blended_dw

    merged_hashes: set[str] = set()
    for src_m in (gen_man, pers_man):
        raw_h = src_m.get("calib_doc_hashes")
        if isinstance(raw_h, list):
            for h in raw_h:
                if isinstance(h, str) and h:
                    merged_hashes.add(h)
    if merged_hashes:
        man["calib_doc_hashes"] = sorted(merged_hashes)

    files_rec = dict(man.get("files") or {})
    files_rec["tokens.pt"] = {
        "shape": list(out_ids.shape),
        "dtype": str(out_ids.dtype),
        "ids_sha256": hashlib.sha256(out_ids.numpy().tobytes()).hexdigest(),
    }
    files_rec["kl_mask.pt"] = {
        "shape": list(out_km.shape),
        "dtype": str(out_km.dtype),
        "mask_sha256": hashlib.sha256(out_km.to(torch.bool).numpy().tobytes()).hexdigest(),
    }
    if out_vm is not None:
        files_rec["valid_mask.pt"] = {
            "shape": list(out_vm.shape),
            "dtype": str(out_vm.dtype),
            "mask_sha256": hashlib.sha256(out_vm.to(torch.bool).numpy().tobytes()).hexdigest(),
        }
    man["files"] = files_rec
    man["personal_blend"] = {
        "blend_frac_requested": float(blend_frac),
        "blend_frac_effective": round(float(len(take_pers_idx)) / float(max(1, new_base)), 4),
        "personal_rows": len(take_pers_idx),
        "general_base_rows": len(keep_gen_idx),
        "extra_coverage_rows": len(extra_gen_idx),
        "general_ids_sha256": str(gen_ids_sha),
        "personal_ids_sha256": str(pers_ids_sha),
        **rel_meta,
    }
    atomic_write_json(out_p / "manifest.json", man, indent=2, sort_keys=True, trailing_newline=True)
    return man


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m fitq.text.personal_blend", description=__doc__)
    p.add_argument("--general", required=True, help="General prebuilt calibration directory")
    p.add_argument("--personal", required=True, help="Personal prebuilt calibration directory")
    p.add_argument("--out", required=True, help="Output joint calibration directory")
    p.add_argument("--blend-frac", type=float, default=DEFAULT_PERSONAL_BLEND_FRAC)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    try:
        man = blend_personal_calib_dir(a.general, a.personal, a.out, blend_frac=a.blend_frac, seed=a.seed)
        pb = man.get("personal_blend") or {}
        print(
            f"[fitq personal_blend] -> {a.out} "
            f"(base={man['base_rows']} [{pb.get('general_base_rows')} gen + {pb.get('personal_rows')} pers, "
            f"eff_frac={pb.get('blend_frac_effective')}, rel={pb.get('reliability')}], "
            f"extra_cov={man.get('extra_coverage_rows', 0)}, long={man.get('long_rows', 0)})",
            flush=True,
        )
        return 0
    except Exception as e:
        print(f"fitq personal_blend: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
