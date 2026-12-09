# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Self-contained stratified multi-domain per-unit sensitivity sweep for ``fitq quantize --quality max``.

Key accuracy & speed properties (SENSFAST.md + H1/H2/B1/M4):
  - Runs in **FP32 with TF32 enabled on CUDA** (SENSFAST.md:94,121: 0.01-0.14% regret vs up to 95% KL error in BF16),
    streaming 1 layer at a time so GPU VRAM stays bounded.
  - Uses **5-bit rotated RTN** for trunk perturbations (avoids spurious MoE routing flips from 4-bit RTN variance).
  - Measures whole-layer ``iso_layer`` RMS (``E[iso_r^2]``) at every layer and whole-layer map logit KL at anchors
    that always include loop boundaries ``{ls-1, ls, le-1, le}``, interpolating map KL per ``(loop_regime, layer_type)``
    over ``iso_layer^2`` (``G_L = KL_interp(L) / iso_layer(L)^2``, SENSFAST.md:45 & damage.py:83-104).
  - Measures **direct end-to-end logit KL** for ``L0`` and ``L1`` units (SENSFAST.md:47) via a **fused single
    downstream pass** across ``l+1..L-1`` (avoiding 6+ redundant full-model reloads).
  - Batches 3D MoE ``_rotated_standin`` across 32 experts at once with GPU-side ``err_e`` / ``norm_e`` reduction
    (eliminating 2,048 ``.item()`` syncs/layer) and persists per-expert normalized errors ``expert_errors`` into
    ``sensitivity.json`` for per-expert allocation (``H4``).
  - Scores ``lm_head`` in FP32 with ``rot_out=1`` (matching ``fitq.convert.ends``) in ONE fused pass for ``W_h6`` and
    ``W_h8``, scaling ``kl_t6`` via the measured head role ratio ``0.262`` (``codes_fitq10.json``) so kurtosis stays
    matched against ``plain8`` (no inversion).
  - Records per-layer per-domain MoE ``route_counts`` in the clean reference pass (0 extra forward passes;
    ``with_kwargs=True`` + router fallback + hard refusal on 0 routes).
  - Uses ``arch.history_refs`` / ``history_pack`` / ``history_out`` on looped models (stores only ``[B, S, D]``
    residual states) and streams KL in ``<= 512``-token chunks directly from ``h_final_norm_cpu`` (zero
    ``logits_ref_cpu`` in host RAM).

Supports multi-GPU sharding via ``--shard I/N`` and bit-exact deterministic merging via ``--merge DIR ...``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from fitq.budget import automap
from fitq.budget.rules import WIDTH_MSE, WIDTH_ORDER
from fitq.convert.runtime.atomic import atomic_write_json

SENSITIVITY_FORMAT = "fitq-sensitivity/1"
SHARD_FORMAT = "fitq-sensitivity-shard/2"
CLEAN_CACHE_FORMAT = "fitq-sens-clean-cache/1"
DEFAULT_MAX_ROWS = 32
DEFAULT_MAX_TOKENS = 1024
DEFAULT_KL_CHUNK_TOKENS = 512
TRUNK_PROBE_BITS = 5
# Measured FITQ 1.0 head role ratio t6 / plain6 from fitq/budget/presets/codes_fitq10.json["codes"]["6"]["vs_plain6_role"]["head"]
HEAD_T6_VS_PLAIN6_RATIO = 0.262


class AutoSensitivityError(ValueError):
    """Hard refusal for invalid auto-sensitivity inputs, unmatched units, or non-finite measurements."""


ADAPTIVE_ROUTE_BATCH_ROWS = 64
ADAPTIVE_ROUTE_MIN_HITS = 10
ADAPTIVE_ROUTE_TAIL_FRAC = 0.05
ADAPTIVE_ROUTE_SPEARMAN_TARGET = 0.99
ADAPTIVE_ROUTE_DEAD_EXPERT_SPEARMAN = 0.995
ADAPTIVE_ROUTE_DEAD_EXPERT_CONSECUTIVE = 2


def auto_route_rows(
    n_experts: int,
    top_k: int,
    *,
    base_rows: int = DEFAULT_MAX_ROWS,
    cap: int = 256,
) -> int:
    """Compute initial clean routing-pass row count for MoE expert coverage.

    Targets >= 2,048 mean routed tokens/expert at 1,024 tokens/row
    (``ceil(2.0 * n_experts / max(1, top_k))``), clamped to ``[base_rows, cap]``.
    Dense models (``n_experts <= 1``) return ``base_rows``.
    """
    if int(n_experts) <= 1:
        return int(base_rows)
    need = int(math.ceil(2.0 * float(n_experts) / float(max(1, int(top_k)))))
    return min(int(cap), max(int(base_rows), need))


def auto_route_rows_ceiling(
    n_experts: int,
    top_k: int,
    *,
    base_rows: int = DEFAULT_MAX_ROWS,
) -> int:
    """Compute safety ceiling on total adaptive MoE routing rows (never scans unboundedly)."""
    if int(n_experts) <= 1:
        return int(base_rows)
    init_r = auto_route_rows(n_experts, top_k, base_rows=base_rows)
    ceil_r = max(192, min(512, (16 * int(n_experts)) // max(1, int(top_k))))
    return max(int(base_rows), init_r, ceil_r)


def _is_auto_route_rows(route_rows: int | str | None) -> bool:
    return route_rows is None or (isinstance(route_rows, str) and route_rows.strip().lower() == "auto")


def _resolve_route_rows(
    route_rows: int | str | None,
    *,
    base_rows: int,
    n_experts: int,
    top_k: int,
) -> int:
    """Resolve ``route_rows`` (``'auto'`` | ``None`` | positive int) into an initial/effective row count."""
    if _is_auto_route_rows(route_rows):
        return max(int(base_rows), auto_route_rows(n_experts, top_k, base_rows=int(base_rows)))
    if isinstance(route_rows, bool):
        raise AutoSensitivityError(f"--route-rows must be 'auto' or a positive integer, got {route_rows!r}")
    try:
        val = int(route_rows)
    except (TypeError, ValueError):
        raise AutoSensitivityError(f"--route-rows must be 'auto' or a positive integer, got {route_rows!r}") from None
    if val < 1:
        raise AutoSensitivityError(f"--route-rows must be >= 1, got {val}")
    return val


def _average_ranks(vals: list[float]) -> list[float]:
    """Compute average tie-aware ranks (1-based) for a 1D numeric sequence."""
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and vals[order[j]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_r
        i = j
    return ranks


def _spearman_rank_corr(a: list[float], b: list[float]) -> float:
    """Compute tie-aware Spearman rank correlation between two equal-length vectors."""
    n = len(a)
    if n != len(b) or n < 2:
        return 1.0
    ra = _average_ranks([float(x) for x in a])
    rb = _average_ranks([float(x) for x in b])
    ma = sum(ra) / float(n)
    mb = sum(rb) / float(n)
    da = [x - ma for x in ra]
    db = [x - mb for x in rb]
    na = math.sqrt(sum(x * x for x in da))
    nb = math.sqrt(sum(x * x for x in db))
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0 if (na <= 1e-12 and nb <= 1e-12) else 0.0
    corr = sum(x * y for x, y in zip(da, db)) / (na * nb)
    return max(-1.0, min(1.0, float(corr)))


def _routing_tail_under_hits_median(
    route_counts: dict[str, dict[Any, list[int | float]]],
    n_experts: int,
    *,
    min_hits: int = ADAPTIVE_ROUTE_MIN_HITS,
) -> float:
    """Median across MoE layers of the fraction of ``(domain, expert)`` cells with ``< min_hits`` hits."""
    if n_experts <= 0 or not route_counts:
        return 1.0
    layers: set[Any] = set()
    for by_l in route_counts.values():
        if isinstance(by_l, dict):
            layers.update(by_l.keys())
    if not layers:
        return 1.0
    fracs: list[float] = []
    for lk in sorted(layers, key=lambda x: int(x)):
        cells = 0
        under = 0
        for by_l in route_counts.values():
            vec = by_l.get(lk)
            if vec is None or len(vec) < n_experts:
                continue
            cells += n_experts
            under += sum(1 for c in vec[:n_experts] if float(c) < float(min_hits))
        if cells > 0:
            fracs.append(float(under) / float(cells))
    if not fracs:
        return 1.0
    fracs.sort()
    m = len(fracs) // 2
    return fracs[m] if len(fracs) % 2 == 1 else 0.5 * (fracs[m - 1] + fracs[m])


def _routing_usage_weights_by_layer(
    route_counts: dict[str, dict[Any, list[int | float]]],
    n_experts: int,
) -> dict[int, list[float]]:
    """Compute per-layer per-expert usage vectors using automap's exact L2-balanced usage formula."""
    if n_experts <= 0 or not route_counts:
        return {}
    rc_int: dict[str, dict[int, list[float]]] = {}
    layers: set[int] = set()
    for dom, by_l in route_counts.items():
        if not isinstance(by_l, dict):
            continue
        d_map: dict[int, list[float]] = {}
        for lk, vec in by_l.items():
            if not isinstance(vec, list) or len(vec) != n_experts:
                continue
            li = int(lk)
            d_map[li] = [float(x) for x in vec]
            layers.add(li)
        if d_map:
            rc_int[str(dom)] = d_map
    out: dict[int, list[float]] = {}
    for li in sorted(layers):
        res = automap._compute_per_expert_usage_and_shares(li, n_experts, rc_int)
        if res is not None:
            out[li] = res[0]
    return out


class _AdaptiveRoutingStopper:
    """Convergence checker for adaptive streaming MoE routing coverage.

    Stops as soon as:
      1. Tail coverage holds (median per-layer fraction of ``(domain, expert)`` cells with ``< min_hits``
         is ``<= tail_frac_target``) AND ranking stability holds (mean Spearman rank correlation of per-expert
         usage weights vs previous batch ``>= spearman_target``, whenever ``>= 2`` batches have run); OR
      2. Ranking stability reaches ``>= dead_expert_spearman_target`` for ``dead_expert_consecutive``
         consecutive batches, so models with genuinely dead experts never scan endlessly.
    """

    def __init__(
        self,
        n_experts: int,
        *,
        min_hits: int = ADAPTIVE_ROUTE_MIN_HITS,
        tail_frac_target: float = ADAPTIVE_ROUTE_TAIL_FRAC,
        spearman_target: float = ADAPTIVE_ROUTE_SPEARMAN_TARGET,
        dead_expert_spearman_target: float = ADAPTIVE_ROUTE_DEAD_EXPERT_SPEARMAN,
        dead_expert_consecutive: int = ADAPTIVE_ROUTE_DEAD_EXPERT_CONSECUTIVE,
    ):
        self.n_experts = int(n_experts)
        self.min_hits = int(min_hits)
        self.tail_frac_target = float(tail_frac_target)
        self.spearman_target = float(spearman_target)
        self.dead_expert_spearman_target = float(dead_expert_spearman_target)
        self.dead_expert_consecutive = max(1, int(dead_expert_consecutive))
        self.batches_seen = 0
        self.prev_weights: dict[int, list[float]] | None = None
        self.high_stab_streak = 0
        self.last_tail_frac = 1.0
        self.last_mean_spearman: float | None = None
        self.stop_reason: str | None = None

    def update(self, route_counts: dict[str, dict[Any, list[int | float]]]) -> tuple[bool, dict[str, Any]]:
        self.batches_seen += 1
        tail_frac = _routing_tail_under_hits_median(route_counts, self.n_experts, min_hits=self.min_hits)
        cur_weights = _routing_usage_weights_by_layer(route_counts, self.n_experts)

        mean_spearman: float | None = None
        if self.prev_weights is not None and cur_weights:
            common = sorted(set(self.prev_weights.keys()) & set(cur_weights.keys()))
            if common:
                mean_spearman = sum(
                    _spearman_rank_corr(self.prev_weights[li], cur_weights[li]) for li in common
                ) / float(len(common))

        self.prev_weights = cur_weights
        self.last_tail_frac = tail_frac
        self.last_mean_spearman = mean_spearman

        if mean_spearman is not None and mean_spearman >= self.dead_expert_spearman_target:
            self.high_stab_streak += 1
        else:
            self.high_stab_streak = 0

        tail_ok = tail_frac <= self.tail_frac_target + 1e-12
        rank_ok = (self.batches_seen < 2) or (
            mean_spearman is not None and mean_spearman >= self.spearman_target - 1e-12
        )
        dead_ok = self.high_stab_streak >= self.dead_expert_consecutive

        should_stop = False
        reason: str | None = None
        if tail_ok and rank_ok:
            should_stop = True
            reason = "converged"
        elif dead_ok:
            should_stop = True
            reason = "ranking_stabilized_dead_experts"
        self.stop_reason = reason
        return should_stop, {
            "batches_seen": self.batches_seen,
            "tail_under_min_frac": tail_frac,
            "mean_spearman": mean_spearman,
            "high_stab_streak": self.high_stab_streak,
            "reason": reason,
        }


def _median_pos(vals: list[float]) -> float:
    pos = sorted(v for v in vals if v > 0.0 and math.isfinite(v))
    if not pos:
        return 1.0
    m = len(pos) // 2
    return pos[m] if len(pos) % 2 == 1 else 0.5 * (pos[m - 1] + pos[m])


def _extract_row_domains(man: dict | None, total_rows: int) -> list[str]:
    """Extract per-row domain labels from ``manifest.json`` when available, else ``['all'] * total_rows``."""
    if not isinstance(man, dict):
        return ["all"] * total_rows
    for key in ("row_categories", "rows_kind", "row_kinds", "kinds"):
        raw = man.get(key)
        if isinstance(raw, list) and len(raw) >= total_rows and all(isinstance(x, str) and x for x in raw[:total_rows]):
            return [str(x) for x in raw[:total_rows]]
    cats = man.get("categories")
    if isinstance(cats, dict) and len(cats) == 1:
        only_cat = next(iter(cats))
        return [str(only_cat)] * total_rows
    return ["all"] * total_rows


def _stratified_row_indices(
    domains: list[str],
    max_rows: int,
    *,
    is_unbroken: list[bool] | None = None,
) -> list[int]:
    """Select up to ``max_rows`` row indices balanced round-robin across all domains.

    When ``is_unbroken`` metadata is available, prioritizes unbroken single-document rows ahead of
    stitched rows within each domain so hybrid linear-attention/SSM sensitivity avoids corrupted states.
    """
    n = len(domains)
    target = min(max(1, int(max_rows)), n)
    by_dom: dict[str, list[int]] = {}
    for idx, dom in enumerate(domains):
        by_dom.setdefault(dom, []).append(idx)
    if is_unbroken is not None and len(is_unbroken) >= n:
        for dom, idxs in by_dom.items():
            by_dom[dom] = [i for i in idxs if is_unbroken[i]] + [i for i in idxs if not is_unbroken[i]]
    dom_order = sorted(by_dom.keys())
    selected: list[int] = []
    pos = {d: 0 for d in dom_order}
    while len(selected) < target:
        progressed = False
        for d in dom_order:
            if len(selected) >= target:
                break
            p = pos[d]
            if p < len(by_dom[d]):
                selected.append(by_dom[d][p])
                pos[d] = p + 1
                progressed = True
        if not progressed:
            break
    return selected


def _load_calib_tokens_stratified_plan(
    text_dir: Path,
    max_rows: int = DEFAULT_MAX_ROWS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    *,
    route_rows: int | None = None,
) -> tuple[torch.Tensor, list[str], list[int], torch.Tensor | None, list[str], list[int]]:
    """Load stratified KL token IDs ``[B, S]`` plus optional strictly disjoint extra routing rows up to ``route_rows``.

    Uses the exact same ``_stratified_row_indices`` ordering so the first ``B`` rows are identical to
    ``_load_calib_tokens_stratified`` and extra routing rows never overlap or double-count any KL row.
    """
    p = Path(text_dir)
    man: dict | None = None
    if p.is_file():
        tok_path = p
    elif (p / "tokens.pt").is_file():
        tok_path = p / "tokens.pt"
        if (p / "manifest.json").is_file():
            try:
                man = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                man = None
    elif (p / "manifest.json").is_file():
        man = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        files = man.get("files") or {}
        first = next(iter(files), None)
        if first is None or not (p / first).is_file():
            raise AutoSensitivityError(f"--text {text_dir}: manifest lists no readable token file")
        tok_path = p / first
    else:
        raise AutoSensitivityError(f"--text {text_dir}: tokens.pt or manifest.json not found")

    ids = torch.load(tok_path, map_location="cpu", weights_only=True)
    if isinstance(ids, dict):
        for _k in ("ids", "input_ids"):
            if ids.get(_k) is not None:
                ids = ids[_k]
                break
        else:
            ids = next(iter(ids.values()), None)
    if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.numel() == 0:
        raise AutoSensitivityError(f"--text {tok_path}: expected non-empty 2D int token tensor")
    ids = ids.to(torch.int64)

    n_total = int(ids.shape[0])
    n_pool = n_total
    if isinstance(man, dict) and isinstance(man.get("base_rows"), int) and man["base_rows"] > 0:
        n_pool = min(n_pool, int(man["base_rows"]))

    all_domains = _extract_row_domains(man, n_pool)
    row_unb: list[bool] | None = None
    if isinstance(man, dict):
        raw_unb = man.get("row_is_unbroken")
        if isinstance(raw_unb, list) and len(raw_unb) >= n_pool:
            row_unb = [bool(x) for x in raw_unb[:n_pool]]
    chosen = _stratified_row_indices(all_domains, max_rows=max_rows, is_unbroken=row_unb)
    seq = max(2, int(max_tokens))
    sel_ids = ids[chosen, :seq].contiguous()
    sel_domains = [all_domains[i] for i in chosen]

    extra_ids: torch.Tensor | None = None
    extra_domains: list[str] = []
    extra_indices: list[int] = []
    target_route = int(route_rows) if route_rows is not None else len(chosen)
    if target_route > len(chosen):
        kl_set = set(chosen)
        chosen_base_route = _stratified_row_indices(
            all_domains, max_rows=min(target_route, n_pool), is_unbroken=row_unb,
        )
        if chosen_base_route[: len(chosen)] != chosen:
            raise AutoSensitivityError("internal error: stratified route prefix mismatch against KL row selection")
        extra_base = [i for i in chosen_base_route if i not in kl_set]
        extra_indices.extend(extra_base)
        extra_domains.extend(all_domains[i] for i in extra_base)

        if len(chosen) + len(extra_indices) < target_route and n_total > n_pool:
            rem = target_route - (len(chosen) + len(extra_indices))
            full_domains = _extract_row_domains(man, n_total)
            tail_domains = full_domains[n_pool:n_total]
            tail_unb: list[bool] | None = None
            if isinstance(man, dict):
                raw_unb_full = man.get("row_is_unbroken")
                if isinstance(raw_unb_full, list) and len(raw_unb_full) >= n_total:
                    tail_unb = [bool(x) for x in raw_unb_full[n_pool:n_total]]
            tail_rel = _stratified_row_indices(tail_domains, max_rows=rem, is_unbroken=tail_unb)
            seen_all = kl_set | set(extra_indices)
            for ri in tail_rel:
                abs_i = n_pool + ri
                if abs_i not in seen_all:
                    seen_all.add(abs_i)
                    extra_indices.append(abs_i)
                    extra_domains.append(full_domains[abs_i])

        if len(extra_indices) != len(set(extra_indices)) or not kl_set.isdisjoint(extra_indices):
            raise AutoSensitivityError("internal error: extra routing row indices overlap KL rows or contain duplicates")
        if extra_indices:
            extra_ids = ids[extra_indices, :seq].contiguous()

    return sel_ids, sel_domains, chosen, extra_ids, extra_domains, extra_indices


def _load_calib_tokens_stratified(
    text_dir: Path,
    max_rows: int = DEFAULT_MAX_ROWS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> tuple[torch.Tensor, list[str]]:
    """Load calibration token IDs ``[B, S]`` and aligned ``row_domains`` balanced across all domains."""
    sel_ids, sel_domains, _, _, _, _ = _load_calib_tokens_stratified_plan(
        text_dir, max_rows=max_rows, max_tokens=max_tokens, route_rows=None,
    )
    return sel_ids, sel_domains


def _load_calib_tokens(text_dir: Path, max_rows: int = DEFAULT_MAX_ROWS, max_tokens: int = DEFAULT_MAX_TOKENS) -> torch.Tensor:
    """Backward-compatible wrapper returning only the stratified token tensor ``[B, S]``."""
    ids, _ = _load_calib_tokens_stratified(text_dir, max_rows=max_rows, max_tokens=max_tokens)
    return ids


def _rht_signs_batched(count: int, dim: int, seed_base: int, seed_stride: int, device: torch.device) -> torch.Tensor:
    """Generate deterministic ``[count, dim]`` +/-1 float32 sign rows matching per-expert seeds."""
    rows: list[torch.Tensor] = []
    for i in range(count):
        g = torch.Generator().manual_seed(int(seed_base + i * seed_stride))
        rows.append(torch.randint(0, 2, (dim,), generator=g, dtype=torch.int8) * 2 - 1)
    return torch.stack(rows, dim=0).to(device=device, dtype=torch.float32)


def _rotated_standin_2d(
    W2: torch.Tensor,
    bits: int,
    seed: int,
    *,
    rot_out: bool = True,
    chunk_rows: int = 8192,
) -> tuple[torch.Tensor, float, float]:
    """Rotated-basis uniform stand-in quantization on 2D ``[N, K]`` with row chunking for large matrices.

    Accumulates ``err_sq`` and ``norm_sq`` on device and syncs once at the end.
    When ``rot_out=False`` (``lm_head``, matching ``fitq.convert.ends``), applies input rotation ONLY (``rot_out = 1``).
    """
    N, K = int(W2.shape[0]), int(W2.shape[1])
    orig_dtype = W2.dtype
    dev = W2.device
    qmax = float((1 << (bits - 1)) - 1)
    use_rot_in = K >= 16 and K % 16 == 0
    use_rot_out = bool(rot_out) and N >= 16 and N % 16 == 0

    from fitq.format.hadamard import RHT
    Ui = RHT(K, seed, device=dev) if use_rot_in else None

    err_acc = torch.zeros((), dtype=torch.float64, device=dev)
    norm_acc = torch.zeros((), dtype=torch.float64, device=dev)
    out = torch.empty_like(W2)

    if not use_rot_out:
        step = max(1, int(chunk_rows))
        for r0 in range(0, N, step):
            r1 = min(N, r0 + step)
            Wf = W2[r0:r1].float()
            Wr = Ui.fwd(Wf) if Ui is not None else Wf
            scale = (Wr.abs().amax(dim=-1, keepdim=True) / qmax).half().float().clamp_min(1e-30)
            Qr = (Wr / scale).round().clamp(-qmax, qmax) * scale
            Q = Ui.inv(Qr) if Ui is not None else Qr
            norm_acc += Wf.pow(2).sum(dtype=torch.float64)
            err_acc += (Q - Wf).pow(2).sum(dtype=torch.float64)
            out[r0:r1] = Q.to(orig_dtype)
            del Wf, Wr, scale, Qr, Q
        return out, float(err_acc.item()), float(norm_acc.item())

    Uo = RHT(N, seed + 1, 128, device=dev)
    b_out = int(Uo.b)
    step = max(b_out, (int(chunk_rows) // b_out) * b_out)
    for r0 in range(0, N, step):
        r1 = min(N, r0 + step)
        Wf = W2[r0:r1].float()
        if r0 == 0 and r1 == N:
            Uo_c = Uo
        else:
            Uo_c = RHT.from_signs(Uo.signs[r0:r1] < 0, b_out, device=dev)
        Wr = Uo_c.fwd((Ui.fwd(Wf) if Ui is not None else Wf).T).T
        scale = (Wr.abs().amax(dim=-1, keepdim=True) / qmax).half().float().clamp_min(1e-30)
        Qr = (Wr / scale).round().clamp(-qmax, qmax) * scale
        Q_in = Uo_c.inv(Qr.T).T
        Q = Ui.inv(Q_in) if Ui is not None else Q_in
        norm_acc += Wf.pow(2).sum(dtype=torch.float64)
        err_acc += (Q - Wf).pow(2).sum(dtype=torch.float64)
        out[r0:r1] = Q.to(orig_dtype)
        del Wf, Wr, scale, Qr, Q_in, Q
    return out, float(err_acc.item()), float(norm_acc.item())


def _rotated_standin_3d(
    W3: torch.Tensor,
    bits: int,
    seed: int,
    *,
    rot_out: bool = True,
    expert_batch: int = 32,
    compute_dev: torch.device | None = None,
    inplace: bool = False,
) -> tuple[torch.Tensor, float, float, list[float]]:
    """Batched 3D MoE rotated-basis stand-in quantization (B1 + H4).

    Processes ``expert_batch`` experts in parallel via batched Hadamard matrix multiplies and GPU-side
    ``err_e`` / ``norm_e`` accumulation (ONE host sync for all E experts instead of 2*E ``.item()`` syncs).
    When ``W3`` is CPU-offloaded and ``compute_dev`` is CUDA, streams chunks of ``expert_batch`` experts
    through ``compute_dev`` while keeping ``out`` on ``W3.device`` (bounded GPU VRAM).
    When ``inplace=True``, overwrites ``W3`` slice-by-slice to avoid a second full 3D allocation in VRAM.
    Returns ``(Q_3d, total_err_sq, total_norm_sq, per_expert_rel_err)``.
    """
    E, N, K = int(W3.shape[0]), int(W3.shape[1]), int(W3.shape[2])
    orig_dtype = W3.dtype
    out_dev = W3.device
    dev = compute_dev if (compute_dev is not None and compute_dev.type == "cuda") else out_dev
    qmax = float((1 << (bits - 1)) - 1)
    use_rot_in = K >= 16 and K % 16 == 0
    use_rot_out = bool(rot_out) and N >= 16 and N % 16 == 0

    from fitq.format.hadamard import hadamard_matrix, pow2_block
    b_in = pow2_block(K) if use_rot_in else 1
    b_out = pow2_block(N, 128) if use_rot_out else 1
    H_in = hadamard_matrix(b_in, dev, torch.float32) if use_rot_in else None
    H_out = hadamard_matrix(b_out, dev, torch.float32) if use_rot_out else None

    out = W3 if inplace else torch.empty_like(W3)
    err_vec = torch.empty(E, dtype=torch.float64, device=dev)
    norm_vec = torch.empty(E, dtype=torch.float64, device=dev)
    step = max(1, int(expert_batch))
    if dev.type == "cuda":
        # ~8 live fp32 [Be, N, K] temporaries per batch (Wf, rotations, scale/Qr, Q, squared diffs): bound them by the
        # free VRAM so 16 GiB cards holding a whole MoE layer never OOM. Batching does not change any result.
        try:
            free_b, _ = torch.cuda.mem_get_info(dev)
            per_e = N * K * 4 * 12
            step = max(1, min(step, int(max(0, free_b - (1 << 30)) // max(1, per_e))))
        except Exception:
            pass

    for e0 in range(0, E, step):
        e1 = min(E, e0 + step)
        Be = e1 - e0
        Wf = W3[e0:e1].to(dev, dtype=torch.float32)
        if use_rot_in:
            si = _rht_signs_batched(Be, K, seed + e0 * 31, 31, dev)
            Wr_in = ((Wf * si[:, None, :]).reshape(Be, N, K // b_in, b_in) @ H_in).reshape(Be, N, K)
        else:
            si = None
            Wr_in = Wf
        if use_rot_out:
            so = _rht_signs_batched(Be, N, seed + e0 * 31 + 1, 31, dev)
            Wr_t = (Wr_in.transpose(-2, -1) * so[:, None, :]).reshape(Be, K, N // b_out, b_out) @ H_out
            Wr = Wr_t.reshape(Be, K, N).transpose(-2, -1)
        else:
            so = None
            Wr = Wr_in
        scale = (Wr.abs().amax(dim=-1, keepdim=True) / qmax).half().float().clamp_min(1e-30)
        Qr = (Wr / scale).round().clamp(-qmax, qmax) * scale
        if use_rot_out:
            Q_t = (Qr.transpose(-2, -1).reshape(Be, K, N // b_out, b_out) @ H_out).reshape(Be, K, N) * so[:, None, :]
            Q_in = Q_t.transpose(-2, -1)
        else:
            Q_in = Qr
        if use_rot_in:
            Q = (Q_in.reshape(Be, N, K // b_in, b_in) @ H_in).reshape(Be, N, K) * si[:, None, :]
        else:
            Q = Q_in
        norm_vec[e0:e1] = Wf.pow(2).sum(dim=(-2, -1), dtype=torch.float64)
        err_vec[e0:e1] = (Q - Wf).pow(2).sum(dim=(-2, -1), dtype=torch.float64)
        out[e0:e1] = Q.to(out_dev, dtype=orig_dtype)
        del Wf, Wr_in, Wr, scale, Qr, Q_in, Q, si, so

    err_list = err_vec.cpu().tolist()
    norm_list = norm_vec.cpu().tolist()
    tot_err = float(sum(err_list))
    tot_norm = float(sum(norm_list))
    per_exp_rel = [round(er / max(nr, 1e-30), 10) for er, nr in zip(err_list, norm_list)]
    return out, tot_err, tot_norm, per_exp_rel


def _rotated_standin_detail(
    W: torch.Tensor,
    bits: int,
    seed: int,
    *,
    rot_out: bool = True,
    chunk_rows: int = 8192,
    expert_batch: int = 32,
    compute_dev: torch.device | None = None,
    inplace: bool = False,
) -> tuple[torch.Tensor, float, float, list[float] | None]:
    """Return ``(W_q, err_sq, norm_sq, per_expert_rel_err_or_None)``."""
    if W.ndim == 3:
        return _rotated_standin_3d(
            W, bits=bits, seed=seed, rot_out=rot_out, expert_batch=expert_batch, compute_dev=compute_dev, inplace=inplace,
        )
    if W.ndim == 2:
        q2, err_sq, norm_sq = _rotated_standin_2d(W, bits=bits, seed=seed, rot_out=rot_out, chunk_rows=chunk_rows)
        return q2, err_sq, norm_sq, None
    return W.clone(), 0.0, 0.0, None


def _rotated_standin(
    W: torch.Tensor,
    bits: int,
    seed: int,
    *,
    rot_out: bool = True,
    chunk_rows: int = 8192,
) -> tuple[torch.Tensor, float]:
    """Backward-compatible wrapper returning ``(W_quantized, relative_mse)``."""
    q, err_sq, norm_sq, _ = _rotated_standin_detail(W, bits=bits, seed=seed, rot_out=rot_out, chunk_rows=chunk_rows)
    rel_mse = (err_sq / norm_sq) if norm_sq > 0.0 else 0.0
    return q, rel_mse


def _unit_seed(uid: str, base_seed: int) -> int:
    h = hashlib.sha256(f"{base_seed}:{uid}".encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def _match_unit_params(layer_mod, layer_idx: int, layer_pfx: str, u: automap.AllocUnit, st=None) -> list[torch.nn.Parameter]:
    """Find the PyTorch parameter(s) inside decoder layer ``layer_mod`` belonging to ``AllocUnit`` ``u``.

    Inverts ``st.arch['checkpoint_local']`` (e.g. Inkling-2 ``attn.wq_du`` -> ``self_attn.q_proj.linear``)
    and applies ``checkpoint_renames`` so every architecture matches 100% of its units.
    Raises ``AutoSensitivityError`` if any unit matches 0 parameters (never silent 0.0 KL!).
    """
    params = dict(layer_mod.named_parameters())
    renames = (st.arch.get("checkpoint_renames") or {}) if st is not None else {}
    ckpt_local = (st.arch.get("checkpoint_local") or {}) if st is not None else {}
    inv_local: dict[str, list[str]] = {}
    for mod_name, ck_name in ckpt_local.items():
        inv_local.setdefault(str(ck_name), []).append(str(mod_name))

    xm = st.experts_module if st is not None else "mlp.experts"
    matched: list[torch.nn.Parameter] = []

    if u.role == "experts":
        kind = "down" if u.uid.endswith(".down") else "gate_up"
        fused = ((st.arch.get("experts") or {}).get("fused") or {}) if st is not None else {}
        cands = [f"{xm}.{kind}_proj", f"{xm}.{kind}", f"mlp.experts.{kind}_proj", f"block_sparse_moe.experts.{kind}_proj"]
        if fused.get(kind):
            cands.append(f"{xm}.{fused[kind]}")
        for cand in cands:
            if cand in params:
                return [params[cand]]
        toks = ("down", "w2") if kind == "down" else ("gate", "up", "w1", "w3")
        for pname, p in params.items():
            if "experts" in pname and pname.endswith(".weight"):
                if any(f".{t}_proj.weight" in pname or f".{t}.weight" in pname for t in toks):
                    matched.append(p)
        if not matched:
            raise AutoSensitivityError(
                f"layer {layer_idx} unit {u.uid}: matched 0 expert parameters in {type(layer_mod).__name__} "
                f"(checked {cands}; available expert params: {[k for k in params if 'expert' in k][:6]})"
            )
        return matched

    seen_ids: set[int] = set()
    for k in u.keys:
        loc = k[len(layer_pfx):] if k.startswith(layer_pfx) else k
        cands = [f"{loc}.weight", loc]
        for mod_name in inv_local.get(loc, ()):
            cands.extend([f"{mod_name}.weight", mod_name])
        for a, b in renames.items():
            if a in f"{loc}.weight":
                loc_w = f"{loc}.weight".replace(a, b)
                cands.append(loc_w)
                if loc_w.endswith(".weight"):
                    loc_stem = loc_w[: -len(".weight")]
                    cands.append(loc_stem)
                    for mod_name in inv_local.get(loc_stem, ()):
                        cands.extend([f"{mod_name}.weight", mod_name])
            if a in loc:
                loc_r = loc.replace(a, b)
                cands.extend([f"{loc_r}.weight", loc_r])
                for mod_name in inv_local.get(loc_r, ()):
                    cands.extend([f"{mod_name}.weight", mod_name])
        found_for_key = False
        for c in cands:
            if c in params:
                p = params[c]
                if id(p) not in seen_ids:
                    matched.append(p)
                    seen_ids.add(id(p))
                found_for_key = True
                break
        if not found_for_key:
            raise AutoSensitivityError(
                f"layer {layer_idx} unit {u.uid}: key {k!r} (local {loc!r}) matched 0 parameters in "
                f"{type(layer_mod).__name__} (tried {cands[:6]}; available: {sorted(params)[:8]})"
            )
    if not matched:
        raise AutoSensitivityError(f"layer {layer_idx} unit {u.uid}: matched 0 parameters for keys {u.keys}")
    return matched


def _per_row_kl(logits_ref: torch.Tensor, logits_q: torch.Tensor, *, chunk_tokens: int = DEFAULT_KL_CHUNK_TOKENS) -> list[float]:
    """Per-row mean token-level KL(p_ref || p_q) in fp32 (guaranteed finite and >= 0).

    Streams 1 row and at most ``chunk_tokens`` tokens at a time so peak VRAM stays bounded (< 2.5 GiB at V=248K).
    """
    B, S = int(logits_ref.shape[0]), int(logits_ref.shape[1])
    step = max(1, int(chunk_tokens))
    vals: list[float] = []
    for r in range(B):
        acc = 0.0
        for t0 in range(0, S, step):
            t1 = min(S, t0 + step)
            lp0 = F.log_softmax(logits_ref[r : r + 1, t0:t1].float(), dim=-1)
            lpq = F.log_softmax(logits_q[r : r + 1, t0:t1].float(), dim=-1)
            p0 = lp0.exp()
            kl_sum = float((p0 * (lp0 - lpq)).sum().item())
            del lp0, lpq, p0
            if not math.isfinite(kl_sum):
                raise AutoSensitivityError(f"non-finite KL encountered during auto sensitivity sweep: {kl_sum!r}")
            acc += kl_sum
        vals.append(max(0.0, acc / float(max(1, S))))
    return vals


def _stream_kl_from_hidden(
    arch,
    h_ref_norm_cpu: torch.Tensor,
    h_q_norm_cpu: torch.Tensor,
    W_ref_dev: torch.Tensor,
    W_q_dev: torch.Tensor,
    dev: torch.device,
    dtype: torch.dtype,
    *,
    chunk_tokens: int = DEFAULT_KL_CHUNK_TOKENS,
) -> list[float]:
    """Stream per-row token-mean KL(p_ref || p_q) directly from final-norm hidden states.

    Recomputes reference and perturbed logits on-the-fly for 1 row x <=``chunk_tokens`` tokens at a time:
    ZERO ``logits_ref_cpu`` in host RAM and < 2.5 GiB peak VRAM even on 248K-vocab models.
    """
    B, S = int(h_ref_norm_cpu.shape[0]), int(h_ref_norm_cpu.shape[1])
    step = max(1, int(chunk_tokens))
    vals: list[float] = []
    for r in range(B):
        acc = 0.0
        for t0 in range(0, S, step):
            t1 = min(S, t0 + step)
            hr = h_ref_norm_cpu[r : r + 1, t0:t1].to(dev, dtype)
            hq = h_q_norm_cpu[r : r + 1, t0:t1].to(dev, dtype) if h_q_norm_cpu is not h_ref_norm_cpu else hr
            lr = arch.logits(hr, W_ref_dev)
            lq = arch.logits(hq, W_q_dev)
            lp0 = F.log_softmax(lr.float(), dim=-1)
            lpq = F.log_softmax(lq.float(), dim=-1)
            p0 = lp0.exp()
            kl_sum = float((p0 * (lp0 - lpq)).sum().item())
            del hr, hq, lr, lq, lp0, lpq, p0
            if not math.isfinite(kl_sum):
                raise AutoSensitivityError(f"non-finite KL encountered during auto sensitivity sweep: {kl_sum!r}")
            acc += kl_sum
        vals.append(max(0.0, acc / float(max(1, S))))
    return vals


def _stream_kl_multi_hidden(
    arch,
    h_ref_norm_cpu: torch.Tensor,
    h_q_list_cpu: list[torch.Tensor],
    W_head_dev: torch.Tensor,
    dev: torch.device,
    dtype: torch.dtype,
    *,
    chunk_tokens: int = DEFAULT_KL_CHUNK_TOKENS,
) -> list[list[float]]:
    """Compute per-row KL for K perturbed final-norm hidden tensors in ONE pass over reference ``log_softmax``!"""
    K = len(h_q_list_cpu)
    if K == 0:
        return []
    B, S = int(h_ref_norm_cpu.shape[0]), int(h_ref_norm_cpu.shape[1])
    step = max(1, int(chunk_tokens))
    out: list[list[float]] = [[] for _ in range(K)]
    inv_s = 1.0 / float(max(1, S))
    for r in range(B):
        accs = torch.zeros(K, dtype=torch.float64, device=dev)
        for t0 in range(0, S, step):
            t1 = min(S, t0 + step)
            hr = h_ref_norm_cpu[r : r + 1, t0:t1].to(dev, dtype)
            lr = arch.logits(hr, W_head_dev)
            lp0 = F.log_softmax(lr.float(), dim=-1)
            p0 = lp0.exp()
            del hr, lr
            for k in range(K):
                hq = h_q_list_cpu[k][r : r + 1, t0:t1].to(dev, dtype)
                lq = arch.logits(hq, W_head_dev)
                lpq = F.log_softmax(lq.float(), dim=-1)
                accs[k] = accs[k] + (p0 * (lp0 - lpq)).sum(dtype=torch.float64)
                del hq, lq, lpq
            del lp0, p0
        row_vals = accs.detach().cpu().tolist()
        for k, kl_sum in enumerate(row_vals):
            if not math.isfinite(kl_sum):
                raise AutoSensitivityError(f"non-finite KL encountered during auto sensitivity sweep: {kl_sum!r}")
            out[k].append(max(0.0, float(kl_sum) * inv_s))
    return out


def _stream_kl_single_head(
    arch,
    h_ref_norm_cpu: torch.Tensor,
    W_ref_dev: torch.Tensor,
    W_q_dev: torch.Tensor,
    dev: torch.device,
    dtype: torch.dtype,
    *,
    chunk_tokens: int = DEFAULT_KL_CHUNK_TOKENS,
) -> list[float]:
    """Compute per-row KL for a single quantized head weight (avoids holding 3 full FP32 heads in VRAM)."""
    B, S = int(h_ref_norm_cpu.shape[0]), int(h_ref_norm_cpu.shape[1])
    step = max(1, int(chunk_tokens))
    inv_s = 1.0 / float(max(1, S))
    out: list[float] = []
    for r in range(B):
        acc = torch.zeros((), dtype=torch.float64, device=dev)
        for t0 in range(0, S, step):
            t1 = min(S, t0 + step)
            hr = h_ref_norm_cpu[r : r + 1, t0:t1].to(dev, dtype)
            lp0 = F.log_softmax(arch.logits(hr, W_ref_dev).float(), dim=-1)
            p0 = lp0.exp()
            lpq = F.log_softmax(arch.logits(hr, W_q_dev).float(), dim=-1)
            acc = acc + (p0 * (lp0 - lpq)).sum(dtype=torch.float64)
            del hr, lp0, p0, lpq
        v = float(acc.item())
        if not math.isfinite(v):
            raise AutoSensitivityError(f"non-finite lm_head KL encountered: {v!r}")
        out.append(max(0.0, v * inv_s))
    return out


def _stream_kl_dual_head(
    arch,
    h_ref_norm_cpu: torch.Tensor,
    W_ref_dev: torch.Tensor,
    W_h6_dev: torch.Tensor,
    W_h8_dev: torch.Tensor,
    dev: torch.device,
    dtype: torch.dtype,
    *,
    chunk_tokens: int = DEFAULT_KL_CHUNK_TOKENS,
) -> tuple[list[float], list[float]]:
    """Compute ``W_h6`` and ``W_h8`` per-row KL in ONE fused pass over reference ``log_softmax`` logits (B1 + H2)."""
    B, S = int(h_ref_norm_cpu.shape[0]), int(h_ref_norm_cpu.shape[1])
    step = max(1, int(chunk_tokens))
    kl6: list[float] = []
    kl8: list[float] = []
    for r in range(B):
        acc6 = 0.0
        acc8 = 0.0
        for t0 in range(0, S, step):
            t1 = min(S, t0 + step)
            hr = h_ref_norm_cpu[r : r + 1, t0:t1].to(dev, dtype)
            lr = arch.logits(hr, W_ref_dev)
            lp0 = F.log_softmax(lr.float(), dim=-1)
            p0 = lp0.exp()
            del lr
            lp6 = F.log_softmax(arch.logits(hr, W_h6_dev).float(), dim=-1)
            s6 = float((p0 * (lp0 - lp6)).sum().item())
            del lp6
            lp8 = F.log_softmax(arch.logits(hr, W_h8_dev).float(), dim=-1)
            s8 = float((p0 * (lp0 - lp8)).sum().item())
            del hr, lp0, p0, lp8
            if not (math.isfinite(s6) and math.isfinite(s8)):
                raise AutoSensitivityError(f"non-finite lm_head KL encountered: kl6={s6!r}, kl8={s8!r}")
            acc6 += s6
            acc8 += s8
        inv_s = 1.0 / float(max(1, S))
        kl6.append(max(0.0, acc6 * inv_s))
        kl8.append(max(0.0, acc8 * inv_s))
    return kl6, kl8


def _token_mean_kl(logits_ref: torch.Tensor, logits_q: torch.Tensor) -> float:
    vals = _per_row_kl(logits_ref, logits_q)
    return sum(vals) / float(max(1, len(vals)))


_MLP_SUBLAYER_ROLES: frozenset[str] = frozenset({"experts", "mlp", "shared"})


def _sublayer_of_role(role: str | None) -> str:
    """Partition transformer layer units into independent residual sublayers ('mlp' vs 'attn').

    Pre-norm attention/linear-attention and MLP/MoE blocks sit behind distinct LayerNorms / HC mixers.
    Measuring anchor map KL separately per sublayer prevents a local RMS spike in one sublayer (for
    example a Gated DeltaNet projection) from diluting the layer gain of the other sublayer's experts.
    """
    return "mlp" if (role in _MLP_SUBLAYER_ROLES) else "attn"


def _sublayer_of_uid(uid: str, role: str | None = None) -> str:
    if role:
        return _sublayer_of_role(role)
    lo = str(uid).lower()
    if any(tok in lo for tok in (".experts", ".mlp", ".shared", ".gate_proj", ".up_proj", ".down_proj", ".w1", ".w2", ".w3")):
        return "mlp"
    return "attn"


def _select_anchor_layers(
    n_layers: int,
    loop_passes: dict[int, int] | None = None,
    regimes: list[str] | None = None,
) -> set[int]:
    """Select anchor layers for end-to-end map KL propagation (H1, P1-4).

    Always includes ``0``, ``1`` (isolating L0's boundary spike from L2..L3), ``n_layers - 1``,
    loop boundary layers ``{ls-1, ls, le-1, le}``, and for every ``(loop_regime, layer_type)``
    regime: earliest and latest layer when ``>= 2``, first interior layer after L0 when the regime
    starts at L0 and has ``>= 3`` layers, evenly spaced interior anchor(s) when ``>= 4`` layers,
    and a max-gap guard (no consecutive anchors in the same regime > 8 physical layers apart when
    intermediate layers exist, preventing 20+ layer blind spots on hybrid minority regimes).
    """
    if n_layers <= 6:
        anchors = set(range(n_layers))
    else:
        step = max(1, (n_layers - 1) // 5)
        anchors = set(range(0, n_layers, step)) | {1, n_layers - 1}
    if loop_passes:
        loop_ls = sorted(int(l) for l, p in loop_passes.items() if int(p) > 1)
        if loop_ls:
            ls, le = loop_ls[0], loop_ls[-1] + 1
            for b in (ls - 1, ls, le - 1, le):
                if 0 <= b < n_layers:
                    anchors.add(b)
    if regimes:
        by_reg: dict[str, list[int]] = {}
        for li, reg in enumerate(regimes[:n_layers]):
            by_reg.setdefault(reg, []).append(li)
        for idxs in by_reg.values():
            n_reg = len(idxs)
            if n_reg >= 1:
                anchors.add(idxs[0])
                anchors.add(idxs[-1])
            if n_reg >= 3 and idxs[0] == 0:
                anchors.add(idxs[1])
            if n_reg >= 4:
                n_want = 3 if n_reg < 6 else (4 if n_reg < 14 else 5)
                if sum(1 for li in idxs if li in anchors) < n_want:
                    for k in range(1, n_want - 1):
                        pos = int(round(k * (n_reg - 1) / float(n_want - 1)))
                        anchors.add(idxs[pos])
            # Close wide physical gaps (> 8 layers) inside any hybrid regime (e.g. full_attention L7..L35)
            idx_pos = {li: pos for pos, li in enumerate(idxs)}
            while True:
                reg_anc = [li for li in idxs if li in anchors]
                added = False
                for a, b in zip(reg_anc, reg_anc[1:]):
                    if b - a > 8 and idx_pos[b] - idx_pos[a] > 1:
                        mid_pos = (idx_pos[a] + idx_pos[b]) // 2
                        anchors.add(idxs[mid_pos])
                        added = True
                if not added:
                    break
    return anchors


def _layer_regimes(n_layers: int, arch, loop_passes: dict[int, int] | None = None) -> list[str]:
    """Classify each layer by ``(loop_regime, layer_type)`` so map KL interpolates separately per regime (H1)."""
    ltypes = getattr(arch, "layer_types", None)
    lp = {int(l): int(p) for l, p in (loop_passes or {}).items() if int(p) > 1}
    ls = min(lp) if lp else -1
    le = (max(lp) + 1) if lp else -1
    out: list[str] = []
    for l in range(n_layers):
        if lp:
            reg = "pre" if l < ls else ("loop" if l < le else "post")
        else:
            reg = "trunk"
        lt = str(ltypes[l]) if (isinstance(ltypes, (list, tuple)) and l < len(ltypes)) else "full"
        out.append(f"{reg}:{lt}")
    return out


def _interp_map_kl_by_regime(
    anchor_map_kl: dict[int, float],
    n_layers: int,
    regimes: list[str] | None = None,
) -> dict[int, float]:
    """Interpolate whole-layer map KL log-linearly in depth within each ``(loop_regime, layer_type)`` regime (H1).

    Log-linear interpolation prevents boundary KL spikes (e.g. L0 being 15x higher than interior layers)
    from linearly dragging adjacent interior layers upward; falls back to linear if either endpoint <= 0.
    Falls back to global anchors if a layer's regime contains no anchor.
    """
    if not anchor_map_kl:
        return {l: 1.0 for l in range(n_layers)}
    all_xs = sorted(anchor_map_kl)
    by_reg: dict[str, list[int]] = {}
    if regimes and len(regimes) == n_layers:
        for l in all_xs:
            by_reg.setdefault(regimes[l], []).append(l)

    def _interp_from(l: int, xs: list[int]) -> float:
        if l in anchor_map_kl:
            return anchor_map_kl[l]
        if l <= xs[0]:
            return anchor_map_kl[xs[0]]
        if l >= xs[-1]:
            return anchor_map_kl[xs[-1]]
        lo = max(x for x in xs if x < l)
        hi = min(x for x in xs if x > l)
        v0, v1 = float(anchor_map_kl[lo]), float(anchor_map_kl[hi])
        t = (l - lo) / float(hi - lo)
        if v0 > 0.0 and v1 > 0.0:
            return math.exp(math.log(v0) + t * (math.log(v1) - math.log(v0)))
        return v0 + (v1 - v0) * t

    out: dict[int, float] = {}
    for l in range(n_layers):
        reg_xs = by_reg.get(regimes[l], []) if (regimes and l < len(regimes)) else []
        out[l] = max(1e-12, _interp_from(l, reg_xs if reg_xs else all_xs))
    return out


def _interp_gains(anchor_gains: dict[int, float], n_layers: int) -> dict[int, float]:
    """Linearly interpolate layer sensitivity gains G_L across depth (backward-compatible helper)."""
    return _interp_map_kl_by_regime(anchor_gains, n_layers, regimes=None)


def _curve_from_probe(kl_probe: float, mse_probe: float | None = None) -> dict[str, float]:
    """Expand a measured probe KL (with measured Frobenius relative MSE) onto the canonical FITQ 1.0 ladder."""
    kl_p = max(0.0, float(kl_probe))
    ref_mse = float(mse_probe) if (mse_probe is not None and mse_probe > 1e-12) else WIDTH_MSE["t5"]
    curve: dict[str, float] = {}
    for w in WIDTH_ORDER:
        curve[w] = round(kl_p * (WIDTH_MSE[w] / ref_mse), 10)
    run = None
    for w in WIDTH_ORDER:
        run = curve[w] if run is None else min(run, curve[w])
        curve[w] = run
    return curve


def _curve_from_kl4(kl4: float, mse4_measured: float | None = None) -> dict[str, float]:
    """Backward-compatible wrapper expanding a 4-bit probe KL onto the canonical FITQ 1.0 ladder."""
    ref_mse = float(mse4_measured) if (mse4_measured is not None and mse4_measured > 1e-12) else WIDTH_MSE["4"]
    return _curve_from_probe(kl4, mse_probe=ref_mse)


_PROC_MEMINFO_PATH = Path("/proc/meminfo")
_CGROUP_V2_MAX_PATH = Path("/sys/fs/cgroup/memory.max")
_CGROUP_V2_CUR_PATH = Path("/sys/fs/cgroup/memory.current")
_CGROUP_V1_LIM_PATH = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
_CGROUP_V1_USE_PATH = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")


def _available_host_ram_bytes(
    *,
    meminfo_path: Path | None = None,
    cgroup_v2_max: Path | None = None,
    cgroup_v2_cur: Path | None = None,
    cgroup_v1_lim: Path | None = None,
    cgroup_v1_use: Path | None = None,
) -> int:
    """Return conservative available host RAM in bytes (min of /proc/meminfo MemAvailable and cgroup v2/v1 headroom).

    Falls back cleanly to 8 GiB when unavailable (e.g. non-Linux hosts).
    """
    fallback = 8 * (1 << 30)
    mi_p = _PROC_MEMINFO_PATH if meminfo_path is None else Path(meminfo_path)
    v2_max_p = _CGROUP_V2_MAX_PATH if cgroup_v2_max is None else Path(cgroup_v2_max)
    v2_cur_p = _CGROUP_V2_CUR_PATH if cgroup_v2_cur is None else Path(cgroup_v2_cur)
    v1_lim_p = _CGROUP_V1_LIM_PATH if cgroup_v1_lim is None else Path(cgroup_v1_lim)
    v1_use_p = _CGROUP_V1_USE_PATH if cgroup_v1_use is None else Path(cgroup_v1_use)

    candidates: list[int] = []

    try:
        if mi_p.is_file():
            for ln in mi_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("MemAvailable:"):
                    parts = ln.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        candidates.append(int(parts[1]) * 1024)
                    break
    except OSError:
        pass

    try:
        if v2_max_p.is_file() and v2_cur_p.is_file():
            raw_max = v2_max_p.read_text(encoding="utf-8").strip()
            raw_cur = v2_cur_p.read_text(encoding="utf-8").strip()
            if raw_max.isdigit() and raw_cur.isdigit():
                lim = int(raw_max)
                cur = int(raw_cur)
                if 0 < lim < (1 << 60):
                    candidates.append(max(0, lim - cur))
    except OSError:
        pass

    try:
        if v1_lim_p.is_file() and v1_use_p.is_file():
            raw_lim = v1_lim_p.read_text(encoding="utf-8").strip()
            raw_use = v1_use_p.read_text(encoding="utf-8").strip()
            if raw_lim.isdigit() and raw_use.isdigit():
                lim = int(raw_lim)
                use = int(raw_use)
                if 0 < lim < (1 << 60):
                    candidates.append(max(0, lim - use))
    except OSError:
        pass

    if not candidates:
        return fallback
    return min(candidates)


def _looped_vram_reserve_gib(dev: torch.device) -> float:
    """Return conservative VRAM reserve (GiB) for looped-model prefetch caching so FP32 attention softmax cannot OOM."""
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 18.0
    try:
        _free_vram, total_vram = torch.cuda.mem_get_info(dev)
        total_gib = float(total_vram) / float(1 << 30)
    except Exception:
        return 24.0
    if total_gib >= 48.0:
        return 24.0
    return min(18.0, total_gib * 0.40)


def _check_cold_expert_coverage(
    route_counts: dict[str, dict[str, list[int]]] | None,
    *,
    n_layers: int | None = None,
    n_experts: int | None = None,
    low_hit_threshold: int = 16,
    zero_frac_warn: float = 0.05,
    low_frac_warn: float = 0.15,
) -> dict[str, Any] | None:
    """Check finalized MoE ``route_counts`` for dead (0-hit) or cold (<16-hit) experts across all domains.

    Emits a clear ``[fitq auto_sensitivity] WARNING:`` message to stderr when >5% of expert slots have 0 hits
    or >15% have <16 hits.
    """
    if not route_counts:
        return None
    moe_layers = sorted({str(lk) for dom_map in route_counts.values() if isinstance(dom_map, dict) for lk in dom_map})
    if not moe_layers:
        return None
    eff_e = (
        int(n_experts)
        if (n_experts is not None and int(n_experts) > 0)
        else max(
            (
                len(cnts)
                for dom_map in route_counts.values()
                if isinstance(dom_map, dict)
                for cnts in dom_map.values()
                if isinstance(cnts, list)
            ),
            default=0,
        )
    )
    if eff_e <= 0:
        return None

    total_slots = len(moe_layers) * eff_e
    zero_hit_count = 0
    low_hit_count = 0
    for lk in moe_layers:
        totals_e = [0] * eff_e
        for dom_map in route_counts.values():
            if not isinstance(dom_map, dict):
                continue
            cnts = dom_map.get(lk)
            if isinstance(cnts, list):
                for e_i in range(min(eff_e, len(cnts))):
                    totals_e[e_i] += int(cnts[e_i])
        for c in totals_e:
            if c == 0:
                zero_hit_count += 1
            if c < low_hit_threshold:
                low_hit_count += 1

    zero_frac = zero_hit_count / float(total_slots)
    low_frac = low_hit_count / float(total_slots)
    warned = (zero_frac > zero_frac_warn) or (low_frac > low_frac_warn)
    if warned:
        print(
            f"[fitq auto_sensitivity] WARNING: cold-expert routing coverage detected across {len(moe_layers)} MoE layer(s) "
            f"({total_slots} expert slots): {zero_hit_count}/{total_slots} ({zero_frac * 100:.1f}%) had 0 hits and "
            f"{low_hit_count}/{total_slots} ({low_frac * 100:.1f}%) had < {low_hit_threshold} hits across all domains. "
            f"Supply more calibration rows (--calib-rows / --route-rows) or mix with the bundled default corpus "
            f"for reliable per-expert bit allocation.",
            file=sys.stderr,
            flush=True,
        )
    return {
        "total_slots": total_slots,
        "moe_layers": len(moe_layers),
        "n_experts": eff_e,
        "zero_hit_count": zero_hit_count,
        "low_hit_count": low_hit_count,
        "zero_frac": zero_frac,
        "low_frac": low_frac,
        "warned": warned,
    }


def _vram_budget_bytes(dev: torch.device, reserve_gib: float = 6.0) -> int:
    """Available CUDA VRAM above headroom reserve (0 on CPU or unavailable CUDA)."""
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    try:
        free_vram, total_vram = torch.cuda.mem_get_info(dev)
        cached_free = max(0, int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)))
    except Exception:
        return 0
    eff_reserve = max(reserve_gib, 10.0) if int(total_vram) >= (32 << 30) else reserve_gib
    avail = int(free_vram) + cached_free
    return max(0, avail - int(eff_reserve * (1 << 30)))


def _same_device(a: torch.device, b: torch.device) -> bool:
    """Compare torch devices safely (handles ``torch.device('cuda')`` vs ``torch.device('cuda:0')``)."""
    if a.type != b.type:
        return False
    if a.index is None or b.index is None:
        return True
    return a.index == b.index


def _extract_experts_inputs(
    args: tuple,
    kwargs: dict,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Extract ``(hidden_states, top_k_index, top_k_weights)`` from an MoE experts module call."""
    x = args[0] if len(args) >= 1 and isinstance(args[0], torch.Tensor) else kwargs.get("hidden_states")
    idx: torch.Tensor | None = None
    wts: torch.Tensor | None = None
    for a in args[1:3]:
        if not isinstance(a, torch.Tensor):
            continue
        if not a.is_floating_point() and idx is None:
            idx = a
        elif a.is_floating_point() and wts is None:
            wts = a
    if idx is None:
        for k in ("top_k_index", "selected_experts", "router_indices"):
            v = kwargs.get(k)
            if isinstance(v, torch.Tensor) and not v.is_floating_point():
                idx = v
                break
    if wts is None:
        for k in ("top_k_weights", "routing_weights", "router_weights"):
            v = kwargs.get(k)
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                wts = v
                break
    return x, idx, wts


def _apply_expert_gate(ex_mod: torch.nn.Module, gu: torch.Tensor, inter_dim: int) -> torch.Tensor:
    """Apply an MoE expert module's native gating activation across all supported families."""
    if hasattr(ex_mod, "_apply_gate"):
        return ex_mod._apply_gate(gu)
    act = getattr(ex_mod, "act_fn", F.silu)
    if gu.shape[-1] == 2 * inter_dim:
        g, u = gu.chunk(2, dim=-1)
        return act(g) * u
    return act(gu)


def _accumulate_routed_energy_chunk(
    ex_mod: torch.nn.Module,
    kind: str,
    orig_w: torch.Tensor,
    x: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    chunk_dom_ids: list[int],
    n_experts: int,
    e_acc: torch.Tensor,
    c_acc: torch.Tensor | None,
) -> None:
    """Accumulate per-domain per-expert residual-stream perturbation energy ``E_d[||g_e (y_{q,e} - y_{0,e})||^2]``.

    Runs purely in the forward pass (zero backward pass), compatible with all MoE families (SwiGLU,
    clamped/softcapped SwiGLU via ``_apply_gate``, ungated ReLU^2, and optional ``post_expert_norm``).
    """
    W_gu_cur = getattr(ex_mod, "gate_up_proj", None)
    W_dn_cur = getattr(ex_mod, "down_proj", None)
    if not (
        isinstance(W_gu_cur, torch.Tensor) and W_gu_cur.ndim == 3
        and isinstance(W_dn_cur, torch.Tensor) and W_dn_cur.ndim == 3
    ):
        return
    b_cur = len(chunk_dom_ids)
    if b_cur <= 0:
        return
    dev = x.device
    x_flat = x.reshape(-1, x.shape[-1])
    idx_flat = top_k_index.reshape(-1, top_k_index.shape[-1])
    wts_flat = top_k_weights.reshape(-1, top_k_weights.shape[-1])
    T, K = int(idx_flat.shape[0]), int(idx_flat.shape[1])
    if T <= 0 or K <= 0 or T != int(x_flat.shape[0]) or (T % b_cur != 0):
        return
    tok_per_row = T // b_cur
    tok_dom = torch.tensor(chunk_dom_ids, device=dev, dtype=torch.int64).repeat_interleave(tok_per_row)

    flat_e = idx_flat.reshape(-1).long()
    order = torch.argsort(flat_e, stable=True)
    cnt_list = torch.bincount(flat_e, minlength=n_experts).tolist()
    tok_idx = order // K
    wts = wts_flat.reshape(-1)[order].float()
    dom_ord = tok_dom[tok_idx]

    W_gu_d = W_gu_cur.data
    W_dn_d = W_dn_cur.data
    inter_dim = int(W_dn_d.shape[-1])
    post_norm = getattr(ex_mod, "post_expert_norm", None)
    orig_same_dev = _same_device(orig_w.device, dev)
    gu_same_dev = _same_device(W_gu_d.device, dev)
    dn_same_dev = _same_device(W_dn_d.device, dev)

    a0 = 0
    for e_i, c in enumerate(cnt_list[:n_experts]):
        if c == 0:
            continue
        t = tok_idx[a0 : a0 + c]
        g = wts[a0 : a0 + c, None]
        d_vec = dom_ord[a0 : a0 + c]
        x_e = x_flat[t]
        w_gu_e = W_gu_d[e_i] if gu_same_dev else W_gu_d[e_i].to(dev)
        w_dn_e = W_dn_d[e_i] if dn_same_dev else W_dn_d[e_i].to(dev)

        if kind == "gate_up":
            w0_gu = orig_w[e_i] if orig_same_dev else orig_w[e_i].to(dev, W_gu_d.dtype)
            h0 = _apply_expert_gate(ex_mod, F.linear(x_e, w0_gu), inter_dim)
            hq = _apply_expert_gate(ex_mod, F.linear(x_e, w_gu_e), inter_dim)
            if post_norm is not None:
                y0 = post_norm(F.linear(h0, w_dn_e), e_i)
                yq = post_norm(F.linear(hq, w_dn_e), e_i)
                dy = (yq - y0).float() * g
            else:
                dy = F.linear(hq - h0, w_dn_e).float() * g
        else:
            w0_dn = orig_w[e_i] if orig_same_dev else orig_w[e_i].to(dev, W_dn_d.dtype)
            h0 = _apply_expert_gate(ex_mod, F.linear(x_e, w_gu_e), inter_dim)
            if post_norm is not None:
                y0 = post_norm(F.linear(h0, w0_dn), e_i)
                yq = post_norm(F.linear(h0, w_dn_e), e_i)
                dy = (yq - y0).float() * g
            else:
                dy = F.linear(h0, w_dn_e - w0_dn).float() * g

        dy_sq = dy.pow(2).sum(dim=-1, dtype=torch.float64)
        e_acc[e_i].scatter_add_(0, d_vec, dy_sq)
        if c_acc is not None:
            c_acc[e_i].scatter_add_(0, d_vec, torch.ones_like(d_vec, dtype=torch.int64))
        a0 += c


def _free_mem(dev: torch.device, *, force: bool = False) -> None:
    if not force and dev.type == "cuda" and torch.cuda.is_available():
        try:
            free_vram, total_vram = torch.cuda.mem_get_info(dev)
            if total_vram > 0 and free_vram >= int(total_vram * 0.25):
                return
        except Exception:
            pass
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def _save_params(params: list[torch.nn.Parameter], dev: torch.device) -> list[torch.Tensor]:
    """Save parameter originals in GPU VRAM when ample headroom exists (avoiding PCIe stalls), else CPU RAM.

    On < 32 GiB cards the probe that follows (stand-in quantization temporaries + the layer forward) needs several GiB
    beyond the saved copy, so originals stay in VRAM only if >= 8 GiB remain free afterwards."""
    if dev.type == "cuda":
        p_bytes = sum(int(p.numel()) * int(p.element_size()) for p in params)
        reserve = 4.0
        try:
            _f, total_b = torch.cuda.mem_get_info(dev)
            if int(total_b) < (32 << 30):
                reserve = 8.0
        except Exception:
            pass
        if p_bytes <= _vram_budget_bytes(dev, reserve_gib=reserve):
            return [p.data.detach().clone() for p in params]
    return [p.data.detach().cpu().clone() for p in params]


def _restore_params(params: list[torch.nn.Parameter], saved: list[torch.Tensor], dev: torch.device) -> None:
    for p, orig in zip(params, saved):
        p.data.copy_(orig if orig.device == p.device else orig.to(p.device))


def _parse_shard(spec: str | None) -> tuple[int, int]:
    if not spec:
        return 0, 1
    parts = str(spec).strip().split("/")
    if len(parts) != 2:
        raise AutoSensitivityError(f"--shard {spec!r}: expected I/N (e.g. 0/2)")
    try:
        idx, total = int(parts[0]), int(parts[1])
    except ValueError:
        raise AutoSensitivityError(f"--shard {spec!r}: shard index and count must be integers") from None
    if total < 1 or not (0 <= idx < total):
        raise AutoSensitivityError(f"--shard {spec!r}: require 0 <= I < N and N >= 1")
    return idx, total


def _run_app(arch, layer_mod, l: int, xb: torch.Tensor, idsb: torch.Tensor, app_idx: int, is_looped: bool) -> torch.Tensor:
    if is_looped:
        return arch.run_layer(layer_mod, l, xb, idsb, app=app_idx)
    return arch.run_layer(layer_mod, l, xb, idsb)


def _group_rows_by_domain(row_domains: list[str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for idx, d in enumerate(row_domains):
        out.setdefault(d, []).append(idx)
    return out


def _write_raw_tensor_bin(fp: Path, t_cpu: torch.Tensor) -> tuple[Path, tuple[int, ...], torch.dtype, int]:
    """Write contiguous CPU tensor as raw binary with zero-copy memoryview + POSIX_FADV_DONTNEED."""
    t_c = t_cpu.detach().cpu().contiguous()
    tb = int(t_c.numel()) * int(t_c.element_size())
    row_b = int(t_c[0].numel()) * int(t_c.element_size()) if t_c.ndim >= 1 and t_c.shape[0] > 0 else tb
    arr = t_c.view(torch.uint8).numpy()
    fd = os.open(fp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with memoryview(arr).cast("B") as mv:
            off = 0
            n_tot = len(mv)
            while off < n_tot:
                off += os.write(fd, mv[off:])
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    finally:
        os.close(fd)
    return (fp, tuple(t_c.shape), t_c.dtype, row_b)


def _read_raw_tensor_slice(
    meta: tuple[Path, tuple[int, ...], torch.dtype, int],
    r0: int,
    r1: int,
    *,
    drop_cache: bool = True,
) -> torch.Tensor:
    """Read rows ``[r0:r1]`` directly from raw binary tensor file via ``os.pread``."""
    fp, shape, dt, row_b = meta
    n_total = int(shape[0]) if shape else 0
    r0_c = max(0, min(n_total, int(r0)))
    r1_c = max(r0_c, min(n_total, int(r1)))
    n_rows = r1_c - r0_c
    if n_rows == 0:
        return torch.empty((0, *shape[1:]), dtype=dt)
    nbytes = n_rows * row_b
    off = r0_c * row_b
    fd = os.open(fp, os.O_RDONLY)
    try:
        buf = bytearray()
        rem = nbytes
        cur_off = off
        while rem > 0:
            chunk = os.pread(fd, rem, cur_off)
            if not chunk:
                raise EOFError(f"{fp}: short read at byte {cur_off}")
            buf.extend(chunk)
            cur_off += len(chunk)
            rem -= len(chunk)
        if drop_cache and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(fd, off, nbytes, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    finally:
        os.close(fd)
    # Win #5: bytearray is freshly allocated & exclusively owned -> zero-copy writable tensor (no redundant .clone()).
    return torch.frombuffer(buf, dtype=dt).reshape((n_rows, *shape[1:]))


class _HistStore:
    """Bounded-RAM FP32 activation history store for looped models (Live Bug #1).

    Keeps entries in CPU RAM up to ``mem_cap_bytes`` (zero disk I/O for small models/tests),
    spilling excess entries as raw FP32 binary files and reading ONLY requested ``[r0:r1]`` slices
    via ``os.pread`` + ``POSIX_FADV_DONTNEED`` (100% bit-exact FP32, cutting host RAM by >80%!).
    """

    def __init__(self, spill_dir: Path, mem_cap_bytes: int):
        self.spill_dir = Path(spill_dir)
        self.mem_cap_bytes = max(0, int(mem_cap_bytes))
        self._mem: dict[int, torch.Tensor] = {}
        self._disk: dict[int, tuple[Path, tuple[int, ...], torch.dtype, int]] = {}
        self._mem_bytes = 0

    def put(self, idx: int, t: torch.Tensor) -> None:
        t_cpu = t.detach().cpu().contiguous()
        tb = int(t_cpu.numel()) * int(t_cpu.element_size())
        if idx in self._mem:
            old = self._mem.pop(idx)
            self._mem_bytes = max(0, self._mem_bytes - int(old.numel()) * int(old.element_size()))
        if self._mem_bytes + tb <= self.mem_cap_bytes:
            self._disk.pop(idx, None)
            self._mem[idx] = t_cpu
            self._mem_bytes += tb
            return
        self.spill_dir.mkdir(parents=True, exist_ok=True)
        fp = self.spill_dir / f"h{int(idx):03d}.bin"
        self._disk[idx] = _write_raw_tensor_bin(fp, t_cpu)
        del t_cpu

    def get_slice(self, idx: int, r0: int, r1: int) -> torch.Tensor:
        if idx in self._mem:
            return self._mem[idx][r0:r1]
        # Win #5: Keep shared clean history pages hot in OS page cache across multiple anchor/direct streams!
        return _read_raw_tensor_slice(self._disk[idx], r0, r1, drop_cache=False)

    def get_full(self, idx: int) -> torch.Tensor:
        if idx in self._mem:
            return self._mem[idx]
        _, shape, _, _ = self._disk[idx]
        return self.get_slice(idx, 0, int(shape[0]))

    @property
    def disk_count(self) -> int:
        return len(self._disk)

    def close(self) -> None:
        self._mem.clear()
        self._disk.clear()
        self._mem_bytes = 0
        if self.spill_dir.exists():
            shutil.rmtree(self.spill_dir, ignore_errors=True)


class _OverlayHist:
    """Per-stream history view over clean ``_HistStore`` / ``_ReadOnlyCleanStore`` with mutated overrides."""

    def __init__(self, base: Any, overrides: dict[int, tuple[bool, Any]], slice_fn):
        self.base = base
        self.overrides = overrides
        self.slice_fn = slice_fn

    def get_slice(self, idx: int, r0: int, r1: int) -> torch.Tensor:
        if idx in self.overrides:
            return self.slice_fn(self.overrides[idx], r0, r1)
        if hasattr(self.base, "get_slice"):
            return self.base.get_slice(idx, r0, r1)
        return self.base[idx][r0:r1]


_UNCACHEABLE = object()
_ATTN_ATTRS = ("self_attn", "linear_attn", "attn", "self_attention")
_MLP_ATTRS = ("mlp", "feed_forward", "block_sparse_moe", "ffn")
_DTYPE_BY_STR: dict[str, torch.dtype] = {
    "torch.float32": torch.float32,
    "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
    "torch.float64": torch.float64,
}


def _clone_attn_out(obj: Any, keep_on_dev: bool) -> Any:
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone() if keep_on_dev else obj.detach().to("cpu", copy=True)
    if isinstance(obj, tuple):
        vals = []
        for x in obj:
            if x is None:
                vals.append(None)
            elif isinstance(x, torch.Tensor):
                vals.append(x.detach().clone() if keep_on_dev else x.detach().to("cpu", copy=True))
            else:
                return _UNCACHEABLE
        return tuple(vals)
    return _UNCACHEABLE


def _attn_out_nbytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, tuple):
        return sum(_attn_out_nbytes(x) for x in obj)
    return 0


def _attn_out_to_dev(obj: Any, dev: torch.device) -> Any:
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        return obj.clone() if _same_device(obj.device, dev) else obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_attn_out_to_dev(x, dev) for x in obj)
    return obj


class _AttnMemo:
    """Bit-exact per-layer attention output memoizer for pure-MLP/expert probes (T1.6).

    Records ``attn_mod``'s return value during the clean pass (or first pure-MLP probe) while verifying
    that ``attn_mod`` finishes strictly before ``mlp_mod`` begins (trace ``["ae", "ax", "me", "mx"]`` per chunk).
    Subsequent pure-MLP/expert probes replay cached ``attn_out`` instead of re-running attention/DeltaNet.
    Keeps cached ``attn_out`` in GPU VRAM when headroom allows (zero PCIe copy), else CPU RAM.
    """

    def __init__(self, layer_mod: torch.nn.Module, dev: torch.device | None = None):
        self.attn_mod = None
        for a in _ATTN_ATTRS:
            m = getattr(layer_mod, a, None)
            if isinstance(m, torch.nn.Module) and any(True for _ in m.parameters()):
                self.attn_mod = m
                break
        self.mlp_mod = None
        for a in _MLP_ATTRS:
            m = getattr(layer_mod, a, None)
            if isinstance(m, torch.nn.Module) and any(True for _ in m.parameters()):
                self.mlp_mod = m
                break
        self.eligible = False
        self.attn_pids: set[int] = set()
        self.mlp_pids: set[int] = set()
        if self.attn_mod is not None and self.mlp_mod is not None and self.attn_mod is not self.mlp_mod:
            self.attn_pids = {id(p) for p in self.attn_mod.parameters()}
            self.mlp_pids = {id(p) for p in self.mlp_mod.parameters()}
            if self.attn_pids and self.mlp_pids and self.attn_pids.isdisjoint(self.mlp_pids):
                self.eligible = True
        self._dev = dev if dev is not None else torch.device("cpu")
        self._vram_cap = min(1 << 30, _vram_budget_bytes(self._dev, reserve_gib=4.0)) if self._dev.type == "cuda" else 0
        self._vram_used = 0
        self._cache: dict[tuple[int, int], Any] = {}
        self._ready_apps: set[int] = set()
        self._bad_apps: set[int] = set()
        self.skip_hits: int = 0

    def is_pure_mlp(self, params: list[torch.nn.Parameter]) -> bool:
        return self.eligible and bool(params) and all(id(p) in self.mlp_pids for p in params)

    def has_app(self, app_idx: int) -> bool:
        return self.eligible and (app_idx in self._ready_apps)

    def can_record(self, app_idx: int) -> bool:
        return self.eligible and (app_idx not in self._ready_apps) and (app_idx not in self._bad_apps)

    def record_chunk(self, app_idx: int, chunk_idx: int, fn):
        trace: list[str] = []
        captured: list[tuple[Any, int]] = []

        def _ae(_m, _i):
            trace.append("ae")

        def _ax(_m, _i, o):
            trace.append("ax")
            nb = _attn_out_nbytes(o)
            keep_gpu = self._dev.type == "cuda" and (self._vram_used + nb <= self._vram_cap)
            val = _clone_attn_out(o, keep_on_dev=keep_gpu)
            captured.append((val, nb if (val is not _UNCACHEABLE and keep_gpu) else 0))

        def _me(_m, _i):
            trace.append("me")

        def _mx(_m, _i, _o):
            trace.append("mx")

        handles = [
            self.attn_mod.register_forward_pre_hook(_ae),
            self.attn_mod.register_forward_hook(_ax),
            self.mlp_mod.register_forward_pre_hook(_me),
            self.mlp_mod.register_forward_hook(_mx),
        ]
        try:
            out = fn()
        finally:
            for h in handles:
                h.remove()
        if trace == ["ae", "ax", "me", "mx"] and len(captured) == 1 and captured[0][0] is not _UNCACHEABLE:
            val, used_nb = captured[0]
            self._cache[(app_idx, chunk_idx)] = val
            self._vram_used += used_nb
        else:
            self._bad_apps.add(app_idx)
        return out

    def finish_record(self, app_idx: int, n_chunks: int) -> None:
        if app_idx in self._bad_apps:
            for c_i in range(n_chunks):
                popped = self._cache.pop((app_idx, c_i), None)
                if popped is not None and self._dev.type == "cuda":
                    # Only decrement _vram_used for tensors still resident on CUDA
                    on_gpu = (
                        (isinstance(popped, torch.Tensor) and popped.is_cuda)
                        or (isinstance(popped, tuple) and any(isinstance(t, torch.Tensor) and t.is_cuda for t in popped))
                    )
                    if on_gpu:
                        self._vram_used = max(0, self._vram_used - _attn_out_nbytes(popped))
            return
        if all((app_idx, c_i) in self._cache for c_i in range(n_chunks)):
            self._ready_apps.add(app_idx)

    def replay_chunk(self, app_idx: int, chunk_idx: int, dev: torch.device, fn):
        cached = self._cache[(app_idx, chunk_idx)]
        orig_fwd = self.attn_mod.forward
        called = [0]

        def _stub(*_args, **_kwargs):
            called[0] += 1
            return _attn_out_to_dev(cached, dev)

        self.attn_mod.forward = _stub
        try:
            out = fn()
        finally:
            self.attn_mod.forward = orig_fwd
        if called[0] == 1:
            self.skip_hits += 1
        return out

    def clear(self) -> None:
        self._cache.clear()
        self._ready_apps.clear()
        self._bad_apps.clear()
        self._vram_used = 0


class _QuantCache:
    """VRAM-first / bounded-RAM CPU / spill cache of quantized parameter stand-ins for a single layer (T1.6).

    Stores each parameter's first-writer-wins quantized tensor in GPU VRAM when free VRAM headroom allows
    (zero PCIe traffic), overflowing seamlessly to CPU RAM and then raw binary disk spill when tight.
    """

    def __init__(self, spill_dir: Path, mem_cap_bytes: int, *, vram_dev: torch.device | None = None, vram_cap_bytes: int = 0):
        self.spill_dir = Path(spill_dir)
        self.mem_cap_bytes = max(0, int(mem_cap_bytes))
        self.vram_dev = vram_dev if (vram_dev is not None and vram_dev.type == "cuda") else None
        self.vram_cap_bytes = max(0, int(vram_cap_bytes)) if self.vram_dev is not None else 0
        self._vram: dict[int, torch.Tensor] = {}
        self._vram_bytes = 0
        self._mem: dict[int, torch.Tensor] = {}
        self._disk: dict[int, tuple[Path, tuple[int, ...], torch.dtype, int]] = {}
        self._mem_bytes = 0
        self._seq = 0

    def put(self, pid: int, t: torch.Tensor) -> None:
        if pid in self._vram or pid in self._mem or pid in self._disk:
            return
        tb = int(t.numel()) * int(t.element_size())
        if self.vram_dev is not None and _same_device(t.device, self.vram_dev) and (self._vram_bytes + tb <= self.vram_cap_bytes):
            self._vram[pid] = t.detach().clone()
            self._vram_bytes += tb
            return
        t_cpu = t.detach().to("cpu", copy=True).contiguous()
        if self._mem_bytes + tb <= self.mem_cap_bytes:
            self._mem[pid] = t_cpu
            self._mem_bytes += tb
            return
        self.spill_dir.mkdir(parents=True, exist_ok=True)
        fp = self.spill_dir / f"q{self._seq}.bin"
        self._seq += 1
        self._disk[pid] = _write_raw_tensor_bin(fp, t_cpu)
        del t_cpu

    def get(self, pid: int, dev: torch.device) -> torch.Tensor | None:
        if pid in self._vram:
            t = self._vram[pid]
            return t if _same_device(t.device, dev) else t.to(dev)
        if pid in self._mem:
            return self._mem[pid].to(dev)
        if pid in self._disk:
            meta = self._disk[pid]
            t = _read_raw_tensor_slice(meta, 0, int(meta[1][0]), drop_cache=True)
            return t.to(dev)
        return None

    def clear(self) -> None:
        self._vram.clear()
        self._vram_bytes = 0
        self._mem.clear()
        for meta in self._disk.values():
            try:
                Path(meta[0]).unlink(missing_ok=True)
            except OSError:
                pass
        self._disk.clear()
        self._mem_bytes = 0
        if self.spill_dir.exists():
            shutil.rmtree(self.spill_dir, ignore_errors=True)


class _LayerPrefetcher:
    """Background 1-layer-ahead safetensors prefetcher with VRAM-first + bounded-RAM cache for looped models (T1.6).

    Falls back directly to ``arch.build_layer(l)`` when ``arch`` has no ``read_layer`` method (unit-test mocks).
    When ``raw_cache_cap_bytes > 0`` (looped schedules where each physical layer runs many times across clean,
    probe, and downstream passes), caches ``read_layer(l)`` tensors for repeated loop layers first in idle GPU
    VRAM (leaving >= 18 GiB headroom for active layer + stand-in probes) and then in bounded host RAM, eliminating
    4x-6x redundant safetensors reads, CPU NVFP4 dequantization, and PCIe transfers.
    """

    def __init__(
        self,
        arch,
        *,
        dev: torch.device | None = None,
        raw_cache_cap_bytes: int = 0,
        priority_layers: set[int] | None = None,
        vram_reserve_gib: float = 18.0,
    ):
        self.arch = arch
        self.enabled = hasattr(arch, "read_layer")
        self._dev = dev
        self._dev_is_cuda = dev is not None and dev.type == "cuda"
        self._raw_cap = max(0, int(raw_cache_cap_bytes))
        self._vram_reserve_gib = float(vram_reserve_gib)
        self._priority = set(priority_layers or ())
        self._vram_cache: dict[int, dict] = {}
        self._raw_cache: dict[int, dict] = {}
        self._raw_bytes = 0
        self._io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sens-prefetch") if self.enabled else None
        self._fut: dict[int, Any] = {}

    @staticmethod
    def _raw_nbytes(raw: dict) -> int:
        total = 0
        for v in raw.values():
            if isinstance(v, torch.Tensor):
                total += int(v.numel()) * int(v.element_size())
            elif hasattr(v, "nbytes"):
                total += int(v.nbytes)
        return total

    def _is_cached(self, l: int) -> bool:
        return (l in self._vram_cache) or (l in self._raw_cache)

    def _maybe_cache(self, l: int, raw: dict | None) -> None:
        if raw is None or self._raw_cap <= 0 or self._is_cached(l):
            return
        nb = self._raw_nbytes(raw)
        is_prio = (not self._priority) or (l in self._priority)
        # Prefer idle HBM2e VRAM for repeated loop layers (leaves >= vram_reserve_gib completely free).
        if (
            is_prio
            and self._dev_is_cuda
            and self._dev is not None
            and nb > 0
            and getattr(self.arch, "offload_experts", "auto") != "always"
        ):
            if nb <= _vram_budget_bytes(self._dev, reserve_gib=self._vram_reserve_gib):
                try:
                    self._vram_cache[l] = {
                        k: (v.to(self._dev) if isinstance(v, torch.Tensor) else v)
                        for k, v in raw.items()
                    }
                    return
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
        if nb > self._raw_cap:
            return
        if is_prio and self._raw_bytes + nb > self._raw_cap:
            for k in [k for k in list(self._raw_cache) if k not in self._priority]:
                evicted = self._raw_cache.pop(k)
                self._raw_bytes = max(0, self._raw_bytes - self._raw_nbytes(evicted))
                if self._raw_bytes + nb <= self._raw_cap:
                    break
        if self._raw_bytes + nb <= self._raw_cap:
            self._raw_cache[l] = raw
            self._raw_bytes += nb

    def _raw_for_build(self, raw: dict) -> dict:
        out: dict = {}
        for k, v in raw.items():
            if isinstance(v, torch.Tensor) and (self._dev is None or _same_device(v.device, self._dev)):
                out[k] = v.clone()
            else:
                out[k] = v
        return out

    def prefetch(self, nxt: int | None) -> None:
        if not self.enabled or nxt is None or nxt in self._fut or self._is_cached(nxt):
            return
        self._fut[nxt] = self._io.submit(self.arch.read_layer, nxt, getattr(self.arch, "read_pool", None))

    def build(self, l: int, nxt: int | None = None):
        if not self.enabled:
            return self.arch.build_layer(l)
        cached = self._vram_cache.get(l)
        if cached is None:
            cached = self._raw_cache.get(l)
        if cached is not None:
            raw = self._raw_for_build(cached)
            for k in list(self._fut):
                if k != nxt:
                    self._fut.pop(k).cancel()
            if nxt is not None:
                self.prefetch(nxt)
            return self.arch.build_layer(l, raw)
        f = self._fut.pop(l, None)
        if f is not None:
            raw = f.result()
        elif self._raw_cap > 0:
            raw = self.arch.read_layer(l, getattr(self.arch, "read_pool", None))
        else:
            raw = None
        if raw is not None:
            self._maybe_cache(l, raw)
            if l in self._vram_cache:
                raw = self._raw_for_build(self._vram_cache[l])
            elif l in self._raw_cache:
                raw = self._raw_for_build(raw)
        for k in list(self._fut):
            if k != nxt:
                self._fut.pop(k).cancel()
        if nxt is not None:
            self.prefetch(nxt)
        return self.arch.build_layer(l, raw)

    def clear_cache(self) -> None:
        self._vram_cache.clear()
        self._raw_cache.clear()
        self._raw_bytes = 0

    def close(self) -> None:
        for f in self._fut.values():
            f.cancel()
        self._fut.clear()
        self.clear_cache()
        if self._io is not None:
            self._io.shutdown(wait=True)
            self._io = None


def _clean_cache_sig(
    model_path: Path,
    ids: torch.Tensor,
    domains: list[str],
    n_layers: int,
    sched: list[tuple[int, int]],
    dtype: torch.dtype,
    is_moe: bool,
    n_experts: int,
    *,
    route_rows: int | str | None = None,
) -> dict[str, Any]:
    cfg_p = model_path / "config.json"
    cfg_sha = hashlib.sha256(cfg_p.read_bytes()).hexdigest() if cfg_p.is_file() else ""
    ids_c = ids.detach().cpu().contiguous()
    ids_sha = hashlib.sha256(ids_c.view(torch.uint8).numpy().tobytes()).hexdigest()
    rr_val: int | str
    if route_rows is None:
        rr_val = int(ids_c.shape[0])
    elif isinstance(route_rows, str):
        rr_val = str(route_rows)
    else:
        rr_val = int(route_rows)
    return {
        "format": CLEAN_CACHE_FORMAT,
        "config_sha256": cfg_sha,
        "ids_sha256": ids_sha,
        "rows": int(ids_c.shape[0]),
        "route_rows": rr_val,
        "seq_len": int(ids_c.shape[1]),
        "domains": list(domains),
        "n_layers": int(n_layers),
        "schedule": [[int(l), int(p)] for l, p in sched],
        "dtype": str(dtype),
        "is_moe": bool(is_moe),
        "n_experts": int(n_experts),
    }


def _write_clean_bin(cache_dir: Path, filename: str, t_cpu: torch.Tensor) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / filename
    tmp = cache_dir / f".{filename}.tmp.{os.getpid()}"
    meta = _write_raw_tensor_bin(tmp, t_cpu)
    os.replace(tmp, dst)
    return {
        "file": filename,
        "shape": [int(x) for x in meta[1]],
        "dtype": str(meta[2]),
        "row_bytes": int(meta[3]),
        "nbytes": int(dst.stat().st_size),
    }


class _ReadOnlyCleanStore:
    """Verified read-only view of a shared clean-pass activation cache across shards (T1.6)."""

    def __init__(self, cache_dir: Path, want_sig: dict[str, Any]):
        self.cache_dir = Path(cache_dir)
        meta_p = self.cache_dir / "clean_meta.json"
        if not meta_p.is_file():
            raise AutoSensitivityError(f"--clean-cache {cache_dir}: missing clean_meta.json")
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise AutoSensitivityError(f"--clean-cache {cache_dir}: unreadable clean_meta.json: {e}") from None
        have_sig = meta.get("signature")
        if have_sig != want_sig:
            diffs = [
                f"{k}: {have_sig.get(k) if isinstance(have_sig, dict) else None!r} != {want_sig[k]!r}"
                for k in want_sig
                if not isinstance(have_sig, dict) or have_sig.get(k) != want_sig[k]
            ]
            raise AutoSensitivityError(f"--clean-cache {cache_dir}: signature mismatch ({'; '.join(diffs[:4])})")
        self._disk: dict[int, tuple[Path, tuple[int, ...], torch.dtype, int]] = {}
        entries = meta.get("entries") or {}
        n_apps = len(want_sig["schedule"])
        for idx in range(n_apps + 1):
            ent = entries.get(str(idx))
            if not isinstance(ent, dict):
                raise AutoSensitivityError(f"--clean-cache {cache_dir}: missing entry {idx}")
            self._disk[idx] = self._parse_entry(ent)
        fn_ent = meta.get("final_norm")
        if not isinstance(fn_ent, dict):
            raise AutoSensitivityError(f"--clean-cache {cache_dir}: missing final_norm entry")
        self._final_norm = self._parse_entry(fn_ent)
        self.route_counts: dict[str, dict[str, list[int]]] | None = meta.get("route_counts")
        raw_rru = meta.get("route_rows_used")
        self.route_rows_used: int | None = int(raw_rru) if raw_rru is not None else None

    def _parse_entry(self, ent: dict[str, Any]) -> tuple[Path, tuple[int, ...], torch.dtype, int]:
        fp = self.cache_dir / str(ent["file"])
        if not fp.is_file():
            raise AutoSensitivityError(f"--clean-cache {self.cache_dir}: missing file {fp.name}")
        if fp.stat().st_size != int(ent["nbytes"]):
            raise AutoSensitivityError(
                f"--clean-cache {self.cache_dir}: {fp.name} size {fp.stat().st_size} != expected {ent['nbytes']}"
            )
        dt = _DTYPE_BY_STR.get(str(ent["dtype"]))
        if dt is None:
            raise AutoSensitivityError(f"--clean-cache {self.cache_dir}: unsupported dtype {ent['dtype']!r}")
        return (fp, tuple(int(x) for x in ent["shape"]), dt, int(ent["row_bytes"]))

    def get_slice(self, idx: int, r0: int, r1: int) -> torch.Tensor:
        return _read_raw_tensor_slice(self._disk[idx], r0, r1, drop_cache=False)

    def get_full(self, idx: int) -> torch.Tensor:
        _, shape, _, _ = self._disk[idx]
        return self.get_slice(idx, 0, int(shape[0]))

    def get_final_norm(self) -> torch.Tensor:
        _, shape, _, _ = self._final_norm
        return _read_raw_tensor_slice(self._final_norm, 0, int(shape[0]), drop_cache=False)

    def close(self) -> None:
        pass


def _assign_shard_work(
    n_layers: int,
    units: list[automap.AllocUnit],
    anchor_layers: set[int],
    direct_layers: set[int],
    shard_idx: int,
    num_shards: int,
    *,
    schedule: list[tuple[int, int]] | None = None,
    return_head_shard: bool = False,
):
    """Balance layer isolation, anchor map propagation (LPT by downstream app count), L0/L1 direct checks,
    and lm_head scoring (assigned to lightest shard) across shards (Live Bug #1 + Win #5)."""
    my_layers = [l for l in range(n_layers) if (l % num_shards) == shard_idx]

    if schedule:
        n_apps = len(schedule)
        first_app: dict[int, int] = {}
        for ai, (li, _p) in enumerate(schedule):
            if li not in first_app:
                first_app[li] = ai
    else:
        n_apps = max(1, int(n_layers))
        first_app = {l: l for l in range(n_layers)}

    # Win #5: LPT (Longest Processing Time first) anchor balancing by downstream application cost (n_apps - start_app)
    anc_loads = [0] * num_shards
    anc_counts = [0] * num_shards
    anc_by_shard: list[set[int]] = [set() for _ in range(num_shards)]
    anc_weighted = sorted(
        anchor_layers,
        key=lambda l: (-(n_apps - first_app.get(l, l)), l),
    )
    for l in anc_weighted:
        w = max(1, n_apps - first_app.get(l, l))
        dst = min(range(num_shards), key=lambda s: (anc_loads[s], anc_counts[s], s))
        anc_by_shard[dst].add(l)
        anc_loads[dst] += w
        anc_counts[dst] += 1
    my_anchors = anc_by_shard[shard_idx]

    by_l: dict[int, list[automap.AllocUnit]] = {}
    for u in units:
        by_l.setdefault(u.layer, []).append(u)
    all_direct_pairs = [(u.uid, l) for l in sorted(direct_layers) for u in by_l.get(l, [])]
    total_loads = list(anc_loads)
    my_direct: set[str] = set()
    for i, (uid, l) in enumerate(all_direct_pairs):
        dst = i % num_shards
        total_loads[dst] += max(1, n_apps - first_app.get(l, l))
        if dst == shard_idx:
            my_direct.add(uid)

    if return_head_shard:
        # Assign lm_head scoring to the lightest shard so shard 0 is never double-loaded with L0 + lm_head!
        head_shard = min(range(num_shards), key=lambda s: (total_loads[s], s))
        return my_layers, my_anchors, my_direct, head_shard
    return my_layers, my_anchors, my_direct


_WIDTH_SORT_ORDER: dict[str, float] = {
    "2": 2.0, "2.5": 2.5, "3": 3.0, "3.5": 3.5, "4": 4.0, "t5": 5.0, "t6": 6.0, "8": 8.0,
}


def _sorted_width_keys(keys) -> list[str]:
    return sorted(keys, key=lambda k: (_WIDTH_SORT_ORDER.get(str(k), 99.0), str(k)))


def _combine_domain_curves(
    domain_curves: dict[str, dict[str, dict[str, float]]],
    all_uids: list[str],
    *,
    max_weight: float = 0.7,
) -> dict[str, dict[str, float]]:
    """Combine median-normalized per-domain curves via worst-domain blend ``w*max + (1-w)*mean``.

    Default ``max_weight=0.7`` matches ``automap.py``'s per-expert routing combiner so a unit that is
    uniquely critical for one domain (e.g. final-layer math/multilingual experts) is never averaged down
    onto a low-bit cliff. Each domain is normalized by its median positive 4-bit trunk KL first.
    """
    if not (0.0 <= max_weight <= 1.0):
        raise ValueError(f"max_weight must be in [0, 1], got {max_weight}")
    doms = sorted(domain_curves.keys())
    if not doms:
        return {}
    if len(doms) == 1:
        return {
            uid: {w: domain_curves[doms[0]][uid][w] for w in _sorted_width_keys(domain_curves[doms[0]][uid].keys())}
            for uid in all_uids
            if uid in domain_curves[doms[0]]
        }

    dom_scales: dict[str, float] = {}
    for d in doms:
        vals = [
            float(c.get("4", c.get("t6", 0.0)))
            for uid, c in domain_curves[d].items()
            if uid != "head"
        ]
        dom_scales[d] = _median_pos(vals)

    global_scale = _median_pos(list(dom_scales.values()))

    combined: dict[str, dict[str, float]] = {}
    for uid in all_uids:
        present = [d for d in doms if uid in domain_curves[d]]
        if not present:
            continue
        w_keys = _sorted_width_keys(domain_curves[present[0]][uid].keys())
        curve: dict[str, float] = {}
        for w in w_keys:
            norm_vals = [
                float(domain_curves[d][uid][w]) / max(dom_scales[d], 1e-12)
                for d in present
                if w in domain_curves[d][uid]
            ]
            mean_v = sum(norm_vals) / float(max(1, len(norm_vals)))
            max_v = max(norm_vals) if norm_vals else 0.0
            blend_v = max_weight * max_v + (1.0 - max_weight) * mean_v
            curve[w] = round(blend_v * global_scale, 10)
        run = None
        for w in w_keys:
            run = curve[w] if run is None else min(run, curve[w])
            curve[w] = run
        combined[uid] = curve
    return combined


def _assemble_sensitivity_doc(
    *,
    model_path: str,
    rows: int,
    seq_len: int,
    seed: int,
    n_layers: int,
    domains: list[str],
    units_meta: list[dict],
    unit_iso_sq_by_domain: dict[str, dict[str, list[float]]],    # dom -> uid -> [E[iso_r^2], frob_mse]
    layer_iso_sq_by_domain: dict[str, dict[int, float]],          # dom -> {layer: E[iso_layer_r^2]}
    layer_map_kl_by_domain: dict[str, dict[int, float]],          # dom -> {anchor_layer: map_kl}
    direct_unit_kl_by_domain: dict[str, dict[str, float]],        # dom -> {uid: direct_kl} (L0, L1)
    layer_regimes: list[str] | None,
    head_curve_by_domain: dict[str, dict[str, float]] | None,
    route_counts: dict[str, dict[str, list[int]]] | None,
    expert_errors: dict[str, list[float]] | None,
    sublayer_map_kl_by_domain: dict[str, dict[str, dict[int, float]]] | None = None,
    route_rows: int | None = None,
    routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] | None = None,
) -> dict:
    """Build the final ``fitq-sensitivity/1`` document from sublayer-isolated anchor map KL + RMS iso^2 + direct L0/L1 KL.

    When ``sublayer_map_kl_by_domain`` (``attn`` vs ``mlp`` anchor map KLs) is present:
      - Each sublayer's anchor KL is interpolated separately per ``(loop_regime, layer_type)`` and
        distributed across that sublayer's units by dimensionless ``unit_iso_sq / sum_sublayer_iso_sq``.
        This prevents a local RMS spike in one sublayer (e.g., Gated DeltaNet) from diluting the other
        sublayer's experts, and prevents RMSNorm-cancelled layer-scale spikes from inflating a single layer.
      - Direct ``L0``/``L1`` unit KLs are capped so ``sum_{u in group} direct_kl[u] <= ref_map_kl`` whenever
        chaotic early-layer saturation causes individual-unit direct KLs to double-count the shared floor
        (leaving linear-regime models untouched where ``sum(direct_kl) <= map_kl``).
    """
    domain_curves: dict[str, dict[str, dict[str, float]]] = {}
    layer_gains_by_domain: dict[str, dict[int, float]] = {}
    all_uids = [u["uid"] for u in units_meta]
    if head_curve_by_domain:
        all_uids.append("head")

    has_sublayer_maps = bool(
        sublayer_map_kl_by_domain
        and any(
            bool((sublayer_map_kl_by_domain.get(d) or {}).get(sb))
            for d in domains
            for sb in ("attn", "mlp")
        )
    )

    for d in domains:
        d_map_kl = layer_map_kl_by_domain.get(d, {})
        interp_kl = _interp_map_kl_by_regime(d_map_kl, n_layers, regimes=layer_regimes)
        d_sub_raw = (sublayer_map_kl_by_domain.get(d) or {}) if sublayer_map_kl_by_domain else {}
        interp_sub_kl: dict[str, dict[int, float]] = {}
        for sb in ("attn", "mlp"):
            sb_anch = d_sub_raw.get(sb) or {}
            if sb_anch:
                interp_sub_kl[sb] = _interp_map_kl_by_regime(sb_anch, n_layers, regimes=layer_regimes)

        d_l_iso = layer_iso_sq_by_domain.get(d, {})
        lg: dict[int, float] = {}
        for l in range(n_layers):
            l_iso_sq = float(d_l_iso.get(l, 0.0))
            if l_iso_sq > 1e-18:
                lg[l] = max(interp_kl[l] / l_iso_sq, 1e-9)
            else:
                lg[l] = max(interp_kl[l], 1e-9)
        layer_gains_by_domain[d] = lg

        d_iso = unit_iso_sq_by_domain.get(d, {})
        sub_iso_sum: dict[tuple[int, str], float] = {}
        for um in units_meta:
            uid = um["uid"]
            l = int(um["layer"])
            sb = _sublayer_of_uid(uid, um.get("role"))
            iso_sq = float((d_iso.get(uid) or [0.0])[0])
            sub_iso_sum[(l, sb)] = sub_iso_sum.get((l, sb), 0.0) + max(0.0, iso_sq)

        # Cap direct L0/L1 unit KLs so chaotic non-additive saturation never double-counts the shared floor.
        d_direct_raw = direct_unit_kl_by_domain.get(d, {})
        d_direct: dict[str, float] = {k: max(0.0, float(v)) for k, v in d_direct_raw.items()}
        if d_direct:
            dir_groups: dict[tuple[int, str | None], list[str]] = {}
            for um in units_meta:
                uid = um["uid"]
                if uid not in d_direct:
                    continue
                l = int(um["layer"])
                sb = _sublayer_of_uid(uid, um.get("role"))
                if (d_sub_raw.get(sb) or {}).get(l) is not None:
                    dir_groups.setdefault((l, sb), []).append(uid)
                elif d_map_kl.get(l) is not None:
                    dir_groups.setdefault((l, None), []).append(uid)
            for (l, sb), grp_uids in dir_groups.items():
                ref_kl = float(d_sub_raw[sb][l]) if sb is not None else float(d_map_kl[l])
                sum_dir = sum(d_direct[u] for u in grp_uids)
                if ref_kl > 0.0 and sum_dir > ref_kl:
                    scale = ref_kl / sum_dir
                    for u in grp_uids:
                        d_direct[u] *= scale

        dc: dict[str, dict[str, float]] = {}
        for um in units_meta:
            uid = um["uid"]
            layer = int(um["layer"])
            sb = _sublayer_of_uid(uid, um.get("role"))
            iso_sq, rel_mse = d_iso.get(uid, [0.0, WIDTH_MSE["t5"]])
            if uid in d_direct:
                kl_probe = float(d_direct[uid])
            elif sb in interp_sub_kl and sub_iso_sum.get((layer, sb), 0.0) > 1e-18:
                kl_probe = float(interp_sub_kl[sb][layer]) * (max(0.0, float(iso_sq)) / sub_iso_sum[(layer, sb)])
            else:
                kl_probe = lg.get(layer, 1.0) * float(iso_sq)
            dc[uid] = _curve_from_probe(kl_probe, mse_probe=float(rel_mse))
        if head_curve_by_domain and d in head_curve_by_domain:
            dc["head"] = {
                w: head_curve_by_domain[d][w]
                for w in _sorted_width_keys(head_curve_by_domain[d].keys())
            }
        domain_curves[d] = dc

    combined_units = _combine_domain_curves(domain_curves, all_uids)
    avg_gains = {
        str(l): round(
            sum(layer_gains_by_domain[d].get(l, 1.0) for d in domains) / float(max(1, len(domains))), 10
        )
        for l in range(n_layers)
    }

    doc: dict[str, Any] = {
        "format": SENSITIVITY_FORMAT,
        "model": str(model_path),
        "method": "rotated_standin_kl_fp32_submapinterp" if has_sublayer_maps else "rotated_standin_kl_fp32_mapinterp",
        "probe_bits": TRUNK_PROBE_BITS,
        "rows": int(rows),
        "seq_len": int(seq_len),
        "seed": int(seed),
        "domains": list(domains),
        "layer_gains": avg_gains,
        "units": combined_units,
    }
    if len(domains) > 1:
        doc["domain_units"] = domain_curves
    if route_counts:
        doc["route_counts"] = route_counts
        doc["route_rows"] = int(route_rows if route_rows is not None else rows)
    if expert_errors:
        doc["expert_errors"] = dict(sorted(expert_errors.items()))
    if routed_energy:
        clean_re: dict[str, dict[str, dict[str, list[float | int]]]] = {}
        for sec in ("gate_up", "down", "counts"):
            sec_m = routed_energy.get(sec)
            if isinstance(sec_m, dict):
                dom_clean: dict[str, dict[str, list[float | int]]] = {}
                for dom in sorted(sec_m.keys()):
                    lm = sec_m.get(dom)
                    if isinstance(lm, dict) and lm:
                        dom_clean[dom] = {str(k): lm[k] for k in sorted(lm.keys(), key=lambda x: int(x))}
                if dom_clean:
                    clean_re[sec] = dom_clean
        if clean_re:
            doc["routed_energy"] = clean_re
    return doc


def merge_shards(shard_inputs: list[Path | str], out_dir: Path | str) -> dict:
    """Deterministically merge ``N`` shard files/dirs from ``--shard I/N`` into ``out_dir/sensitivity.json``."""
    shard_files: list[Path] = []
    for item in shard_inputs:
        p = Path(item)
        if p.is_file():
            shard_files.append(p)
        elif p.is_dir():
            found = sorted(p.glob("shard_*_of_*.json"))
            if not found:
                raise AutoSensitivityError(f"--merge {p}: no shard_*_of_*.json files found")
            shard_files.extend(found)
        else:
            raise AutoSensitivityError(f"--merge {p}: file or directory not found")
    if not shard_files:
        raise AutoSensitivityError("--merge: no shard files supplied")

    shards = [json.loads(fp.read_text(encoding="utf-8")) for fp in shard_files]
    for fp, s in zip(shard_files, shards):
        if s.get("format") != SHARD_FORMAT:
            raise AutoSensitivityError(f"--merge {fp}: unexpected format {s.get('format')!r} (expected {SHARD_FORMAT!r})")

    num_shards = int(shards[0]["num_shards"])
    seen_indices = sorted(int(s["shard"]) for s in shards)
    if seen_indices != list(range(num_shards)):
        raise AutoSensitivityError(f"--merge: expected shard indices 0..{num_shards - 1}, got {seen_indices}")

    ref = shards[0]
    for s in shards[1:]:
        for k in ("model", "rows", "seq_len", "seed", "n_layers", "domains"):
            if s.get(k) != ref.get(k):
                raise AutoSensitivityError(f"--merge: shard mismatch on {k!r}: {s.get(k)!r} != {ref.get(k)!r}")
        if "route_rows" in ref and "route_rows" in s and s.get("route_rows") != ref.get("route_rows"):
            raise AutoSensitivityError(
                f"--merge: shard mismatch on 'route_rows': {s.get('route_rows')!r} != {ref.get('route_rows')!r}"
            )

    domains = list(ref["domains"])
    unit_iso_sq_by_domain: dict[str, dict[str, list[float]]] = {d: {} for d in domains}
    layer_iso_sq_by_domain: dict[str, dict[int, float]] = {d: {} for d in domains}
    layer_map_kl_by_domain: dict[str, dict[int, float]] = {d: {} for d in domains}
    sublayer_map_kl_by_domain: dict[str, dict[str, dict[int, float]]] = {d: {"attn": {}, "mlp": {}} for d in domains}
    direct_unit_kl_by_domain: dict[str, dict[str, float]] = {d: {} for d in domains}
    head_curve_by_domain: dict[str, dict[str, float]] | None = None
    route_counts: dict[str, dict[str, list[int]]] | None = None
    expert_errors: dict[str, list[float]] = {}
    routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] = {
        "gate_up": {d: {} for d in domains},
        "down": {d: {} for d in domains},
        "counts": {d: {} for d in domains},
    }

    for s in sorted(shards, key=lambda d: int(d["shard"])):
        for d in domains:
            unit_iso_sq_by_domain[d].update(s.get("unit_iso_sq_by_domain", {}).get(d, {}))
            for lk, iv in s.get("layer_iso_sq_by_domain", {}).get(d, {}).items():
                layer_iso_sq_by_domain[d][int(lk)] = float(iv)
            for lk, kv in s.get("layer_map_kl_by_domain", {}).get(d, {}).items():
                layer_map_kl_by_domain[d][int(lk)] = float(kv)
            s_sub = (s.get("sublayer_map_kl_by_domain") or {}).get(d) or {}
            for sb in ("attn", "mlp"):
                for lk, kv in (s_sub.get(sb) or {}).items():
                    sublayer_map_kl_by_domain[d][sb][int(lk)] = float(kv)
            direct_unit_kl_by_domain[d].update(s.get("direct_unit_kl_by_domain", {}).get(d, {}))
        if s.get("head_curve_by_domain"):
            head_curve_by_domain = s["head_curve_by_domain"]
        if s.get("route_counts") and route_counts is None:
            route_counts = s["route_counts"]
        if s.get("expert_errors"):
            expert_errors.update(s["expert_errors"])
        s_re = s.get("routed_energy")
        if isinstance(s_re, dict):
            for sec in ("gate_up", "down", "counts"):
                sec_m = s_re.get(sec)
                if isinstance(sec_m, dict):
                    for d in domains:
                        dm = sec_m.get(d)
                        if isinstance(dm, dict):
                            for lk, vec in dm.items():
                                routed_energy[sec][d][str(lk)] = vec

    if route_counts:
        _check_cold_expert_coverage(route_counts, n_layers=int(ref["n_layers"]))

    has_sub = any(bool(sublayer_map_kl_by_domain[d][sb]) for d in domains for sb in ("attn", "mlp"))
    has_re = any(bool(routed_energy[sec][d]) for sec in ("gate_up", "down") for d in domains)
    doc = _assemble_sensitivity_doc(
        model_path=ref["model"],
        rows=int(ref["rows"]),
        seq_len=int(ref["seq_len"]),
        seed=int(ref["seed"]),
        n_layers=int(ref["n_layers"]),
        domains=domains,
        units_meta=ref["units_meta"],
        unit_iso_sq_by_domain=unit_iso_sq_by_domain,
        layer_iso_sq_by_domain=layer_iso_sq_by_domain,
        layer_map_kl_by_domain=layer_map_kl_by_domain,
        direct_unit_kl_by_domain=direct_unit_kl_by_domain,
        layer_regimes=ref.get("layer_regimes"),
        head_curve_by_domain=head_curve_by_domain,
        route_counts=route_counts,
        expert_errors=expert_errors if expert_errors else None,
        sublayer_map_kl_by_domain=sublayer_map_kl_by_domain if has_sub else None,
        route_rows=ref.get("route_rows"),
        routed_energy=routed_energy if has_re else None,
    )
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sens_file = out_path / "sensitivity.json"
    atomic_write_json(sens_file, doc, indent=2, sort_keys=True, trailing_newline=True)
    return {"path": str(sens_file), "document": doc}


@torch.no_grad()
def run_auto_sensitivity(
    model_dir: Path | str,
    text_dir: Path | str,
    out_dir: Path | str,
    *,
    device: str = "cuda",
    model_settings: str | None = None,
    max_rows: int = DEFAULT_MAX_ROWS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    route_rows: int | str | None = "auto",
    seed: int = 0,
    shard: str | None = None,
    clean_cache_dir: Path | str | None = None,
    clean_only: bool = False,
    offload_experts: str = "auto",
    offload_expert_chunk: int | None = None,
) -> dict:
    """Run deterministic FP32+TF32 multi-domain sensitivity sweep and write ``sensitivity.json`` (or shard).

    When ``clean_cache_dir`` is given, the first shard to run writes verified clean-pass hidden states and
    final-norm outputs there atomically, and subsequent shards reuse them to skip redundant full-model
    clean passes (100% identical sensitivity scores).
    """
    model_path = Path(model_dir)
    text_path = Path(text_dir)
    out_path = Path(out_dir)
    cache_path = Path(clean_cache_dir) if clean_cache_dir is not None else None
    shard_idx, num_shards = _parse_shard(shard)

    info = automap.inspect_model(model_path, model_settings=model_settings)
    units: list[automap.AllocUnit] = list(info["units"])
    lm_head_unit: automap.AllocUnit | None = info["lm_head_unit"]
    n_layers: int = info["n_layers"]
    is_moe: bool = bool(info["is_moe"])
    n_experts: int = int(info.get("n_experts") or 0)
    top_k: int = int(info.get("topk") or 0)
    loop_passes: dict[int, int] = dict(info.get("loop_passes") or {})
    st = info.get("settings")

    is_adaptive_route = bool(is_moe and n_experts > 0 and _is_auto_route_rows(route_rows))
    resolved_route_rows = _resolve_route_rows(
        route_rows,
        base_rows=int(max_rows),
        n_experts=(n_experts if is_moe else 0),
        top_k=top_k,
    )
    route_ceiling = (
        auto_route_rows_ceiling(n_experts, top_k, base_rows=int(max_rows))
        if is_adaptive_route
        else resolved_route_rows
    )
    ids, row_domains, _kl_idxs, all_extra_ids, all_extra_domains, _extra_idxs = _load_calib_tokens_stratified_plan(
        text_path,
        max_rows=max_rows,
        max_tokens=max_tokens,
        route_rows=(route_ceiling if (is_moe and n_experts > 0) else None),
    )
    B, S = int(ids.shape[0]), int(ids.shape[1])
    init_extra_n = min(len(all_extra_domains), max(0, resolved_route_rows - B)) if all_extra_ids is not None else 0
    extra_route_ids: torch.Tensor | None = all_extra_ids[:init_extra_n] if (all_extra_ids is not None and init_extra_n > 0) else None
    extra_route_domains: list[str] = all_extra_domains[:init_extra_n] if init_extra_n > 0 else []
    adapt_extra_ids: torch.Tensor | None = (
        all_extra_ids[init_extra_n:]
        if (is_adaptive_route and all_extra_ids is not None and len(all_extra_domains) > init_extra_n)
        else None
    )
    adapt_extra_domains: list[str] = all_extra_domains[init_extra_n:] if adapt_extra_ids is not None else []
    del all_extra_ids
    eff_route_rows = B + init_extra_n
    sig_route_rows: int | str = f"auto:{route_ceiling}" if is_adaptive_route else eff_route_rows
    dom_rows = _group_rows_by_domain(row_domains)
    domains = sorted(dom_rows.keys())

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    # H1 (SENSFAST.md:94,121): ALWAYS run sensitivity in FP32 with TF32 enabled on CUDA (never BF16!)
    dtype = torch.float32
    from fitq.convert.runtime.compat import restore_fp32_state, set_tf32_fp32
    prev_fp32_state = set_tf32_fp32() if dev.type == "cuda" else None

    from fitq.convert.arch import load_arch
    arch = None
    own_read_pool = None
    prefetcher: _LayerPrefetcher | None = None
    spill_dir: Path | None = None
    hist_dir: Path | None = None
    hist_store: Any = None
    try:
        arch = load_arch(
            str(model_path),
            str(dev),
            dtype,
            settings=model_settings,
            offload_experts=offload_experts,
            offload_expert_chunk=offload_expert_chunk,
        )
        if getattr(arch, "read_pool", None) is None and hasattr(arch, "read_layer"):
            own_read_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="sens-ck-read")
            arch.read_pool = own_read_pool
        sched: list[tuple[int, int]] = list(getattr(arch, "schedule", None) or [(l, 0) for l in range(n_layers)])
        is_looped = [l for l, _ in sched] != list(range(n_layers))
        has_history = all(hasattr(arch, fn) for fn in ("history_refs", "history_pack", "history_out"))
        apps_of: dict[int, list[int]] = {}
        for app_idx, (l, _p) in enumerate(sched):
            apps_of.setdefault(l, []).append(app_idx)
        loop_priority = {l for l, apps in apps_of.items() if len(apps) > 1}
        raw_cache_cap = (
            min(4 * (1 << 30), max(1 * (1 << 30), (8 * (1 << 30)) // max(1, num_shards)))
            if is_looped
            else 0
        )
        prefetch_vram_reserve = _looped_vram_reserve_gib(dev) if is_looped else 18.0
        prefetcher = _LayerPrefetcher(
            arch,
            dev=dev,
            raw_cache_cap_bytes=raw_cache_cap,
            priority_layers=loop_priority,
            vram_reserve_gib=prefetch_vram_reserve,
        )

        if dev.type == "cuda":
            free_b = _vram_budget_bytes(dev, reserve_gib=4.0)
            tok_target = 16384 if free_b >= (32 << 30) else (8192 if free_b >= (16 << 30) else 4096)
        else:
            tok_target = 4096
        row_bs = max(1, min(B, tok_target // max(1, S)))

        if clean_only and cache_path is None:
            raise AutoSensitivityError("--clean-only requires --clean-cache DIR")
        clean_sig = _clean_cache_sig(
            model_path, ids, domains, n_layers, sched, dtype, is_moe, n_experts,
            route_rows=sig_route_rows,
        )
        clean_reader: _ReadOnlyCleanStore | None = None
        write_clean_cache = False
        if cache_path is not None:
            if (cache_path / "clean_meta.json").is_file():
                clean_reader = _ReadOnlyCleanStore(cache_path, clean_sig)
                if clean_reader.route_rows_used is not None:
                    eff_route_rows = int(clean_reader.route_rows_used)
                if clean_only:
                    return {"path": str(cache_path / "clean_meta.json"), "clean_only": True}
            else:
                write_clean_cache = True

        need_clean_routes = is_moe and n_experts > 0 and (shard_idx == 0 or write_clean_cache)
        route_counts: dict[str, dict[str, list[int]]] = {d: {} for d in domains} if need_clean_routes else {}
        if not need_clean_routes or clean_reader is not None:
            extra_route_ids = None
            extra_route_domains = []
            adapt_extra_ids = None
            adapt_extra_domains = []
        expert_errors: dict[str, list[float]] = {}
        dom_to_idx: dict[str, int] = {d: i for i, d in enumerate(domains)}
        n_doms = len(domains)
        routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] = {
            "gate_up": {d: {} for d in domains},
            "down": {d: {} for d in domains},
            "counts": {d: {} for d in domains},
        }
        re_counts_done_layers: set[int] = set()

        def _make_routed_energy_ctx(
            layer_mod,
            l: int,
            u: automap.AllocUnit,
            params: list[torch.nn.Parameter],
            orig_w: torch.Tensor | None,
        ) -> dict[str, Any] | None:
            if not (is_moe and n_experts > 0 and u.role == "experts" and orig_w is not None and len(params) == 1 and params[0].ndim == 3):
                return None
            ex_mod = arch.experts(layer_mod) if hasattr(arch, "experts") else None
            if ex_mod is None:
                return None
            kind = "down" if u.uid.endswith(".down") else "gate_up"
            e_acc = torch.zeros((n_experts, n_doms), dtype=torch.float64, device=dev)
            c_acc = (
                torch.zeros((n_experts, n_doms), dtype=torch.int64, device=dev)
                if (l not in re_counts_done_layers)
                else None
            )
            return {
                "ex_mod": ex_mod,
                "kind": kind,
                "orig_w": orig_w,
                "e_acc": e_acc,
                "c_acc": c_acc,
            }

        def _record_routed_energy(re_ctx: dict[str, Any] | None, l: int, uid: str) -> None:
            if re_ctx is None:
                return
            e_acc = re_ctx["e_acc"]
            if not bool(torch.isfinite(e_acc).all()):
                raise AutoSensitivityError(f"non-finite routed output-perturbation energy on {uid}")
            e_mat = e_acc.detach().cpu().tolist()
            kind = str(re_ctx["kind"])
            l_key = str(l)
            for di, d in enumerate(domains):
                routed_energy[kind][d][l_key] = [float(e_mat[e_i][di]) for e_i in range(n_experts)]
            c_acc = re_ctx["c_acc"]
            if c_acc is not None:
                c_mat = c_acc.detach().cpu().tolist()
                for di, d in enumerate(domains):
                    routed_energy["counts"][d][l_key] = [int(c_mat[e_i][di]) for e_i in range(n_experts)]
                re_counts_done_layers.add(l)

        def _ple_ctx(layers_seq, *tok_ids_list: torch.Tensor):
            if hasattr(arch, "ple_cache"):
                use_ids = tok_ids_list if tok_ids_list else (ids,)
                return arch.ple_cache(layers_seq, *use_ids)
            return nullcontext()

        def _get_h_slice(hist_map, idx: int, r0: int, r1: int) -> torch.Tensor:
            if hasattr(hist_map, "get_slice"):
                return hist_map.get_slice(idx, r0, r1)
            return hist_map[idx][r0:r1]

        def _pack_input_chunk(hist_map, app_idx: int, r0: int, r1: int) -> torch.Tensor:
            if has_history:
                refs = arch.history_refs(app_idx)
                need = sorted({j for js in refs.values() for j in js})
                sub = {j: _get_h_slice(hist_map, j, r0, r1).to(dev, dtype) for j in need}
                return arch.history_pack(app_idx, sub)
            return _get_h_slice(hist_map, app_idx, r0, r1).to(dev, dtype)

        def _extract_top_idx(args: tuple, kwargs: dict) -> torch.Tensor | None:
            if len(args) >= 2 and isinstance(args[1], torch.Tensor) and not args[1].is_floating_point():
                return args[1]
            if len(args) >= 3 and isinstance(args[2], torch.Tensor) and not args[2].is_floating_point():
                return args[2]
            for k in ("top_k_index", "selected_experts", "router_indices"):
                v = kwargs.get(k)
                if isinstance(v, torch.Tensor) and not v.is_floating_point():
                    return v
            return None

        def _run_layer_batched(
            layer_mod,
            l: int,
            hist_map: Any,
            app_idx: int,
            record_routes: bool = False,
            attn_memo: _AttnMemo | None = None,
            attn_mode: str = "off",
            *,
            tok_ids: torch.Tensor | None = None,
            tok_domains: list[str] | None = None,
            routed_energy_ctx: dict[str, Any] | None = None,
        ) -> torch.Tensor:
            cur_ids = ids if tok_ids is None else tok_ids
            cur_doms = row_domains if tok_domains is None else tok_domains
            cur_B = int(cur_ids.shape[0])
            out_chunks: list[torch.Tensor] = []
            hook_handles: list = []
            ex_captured: list[torch.Tensor] = []
            rtr_captured: list[torch.Tensor] = []
            re_chunk_dom_ids: list[int] = []
            if record_routes and is_moe and n_experts > 0:
                ex_mod = arch.experts(layer_mod) if hasattr(arch, "experts") else None
                rtr_mod = arch.router(layer_mod) if hasattr(arch, "router") else None
                if ex_mod is not None:
                    def _pre_ex(_mod, args, kwargs):
                        t = _extract_top_idx(args, kwargs)
                        if t is not None:
                            ex_captured.append(t.detach().cpu())
                    hook_handles.append(ex_mod.register_forward_pre_hook(_pre_ex, with_kwargs=True))
                if rtr_mod is not None:
                    def _post_rtr(_mod, _inp, out):
                        if isinstance(out, tuple):
                            if len(out) >= 3 and isinstance(out[2], torch.Tensor) and not out[2].is_floating_point():
                                rtr_captured.append(out[2].detach().cpu())
                            elif len(out) >= 2 and isinstance(out[1], torch.Tensor) and not out[1].is_floating_point():
                                rtr_captured.append(out[1].detach().cpu())
                    hook_handles.append(rtr_mod.register_forward_hook(_post_rtr))
            if routed_energy_ctx is not None:
                re_ex_mod = routed_energy_ctx["ex_mod"]

                def _pre_re(_mod, args, kwargs):
                    xh, ti, tw = _extract_experts_inputs(args, kwargs)
                    if xh is not None and ti is not None and tw is not None:
                        _accumulate_routed_energy_chunk(
                            re_ex_mod,
                            routed_energy_ctx["kind"],
                            routed_energy_ctx["orig_w"],
                            xh,
                            ti,
                            tw,
                            re_chunk_dom_ids,
                            n_experts,
                            routed_energy_ctx["e_acc"],
                            routed_energy_ctx["c_acc"],
                        )

                hook_handles.append(re_ex_mod.register_forward_pre_hook(_pre_re, with_kwargs=True))
            n_chunks = 0
            try:
                for c_idx, r0 in enumerate(range(0, cur_B, row_bs)):
                    n_chunks += 1
                    r1 = min(cur_B, r0 + row_bs)
                    xb = _pack_input_chunk(hist_map, app_idx, r0, r1)
                    idsb = cur_ids[r0:r1]
                    ex_captured.clear()
                    rtr_captured.clear()
                    if routed_energy_ctx is not None:
                        re_chunk_dom_ids[:] = [dom_to_idx[cur_doms[i]] for i in range(r0, r1)]
                    if attn_memo is not None and attn_mode == "record" and attn_memo.can_record(app_idx):
                        yb = attn_memo.record_chunk(
                            app_idx, c_idx, lambda: _run_app(arch, layer_mod, l, xb, idsb, app_idx, is_looped)
                        )
                    elif attn_memo is not None and attn_mode == "replay" and attn_memo.has_app(app_idx):
                        yb = attn_memo.replay_chunk(
                            app_idx, c_idx, dev, lambda: _run_app(arch, layer_mod, l, xb, idsb, app_idx, is_looped)
                        )
                    else:
                        yb = _run_app(arch, layer_mod, l, xb, idsb, app_idx, is_looped)
                    yb_h = arch.history_out(yb) if has_history else yb
                    out_chunks.append(yb_h.detach().cpu())
                    if record_routes and need_clean_routes:
                        top_idx = ex_captured[-1] if ex_captured else (rtr_captured[-1] if rtr_captured else None)
                        if top_idx is not None:
                            b_cur = r1 - r0
                            top_idx_b = top_idx.reshape(b_cur, -1)
                            l_key = str(l)
                            for j in range(b_cur):
                                dom = cur_doms[r0 + j]
                                cnts = route_counts.setdefault(dom, {}).setdefault(l_key, [0] * n_experts)
                                bc = torch.bincount(top_idx_b[j].long(), minlength=n_experts)[:n_experts].tolist()
                                for e_i, v_i in enumerate(bc):
                                    cnts[e_i] += int(v_i)
                    del xb, yb, yb_h
                if attn_memo is not None and attn_mode == "record":
                    attn_memo.finish_record(app_idx, n_chunks)
            finally:
                for hh in hook_handles:
                    hh.remove()
            return torch.cat(out_chunks, dim=0)

        def _run_extra_routing_pass(
            ex_ids: torch.Tensor,
            ex_domains: list[str],
        ) -> None:
            """Zero-spill O(1)-memory streaming clean pass over extra rows solely to accumulate MoE ``route_counts``."""
            ex_B = int(ex_ids.shape[0])
            if ex_B <= 0 or not need_clean_routes:
                return
            ex_last_use: dict[int, int] = {}
            if has_history:
                for a_i in range(len(sched)):
                    refs = arch.history_refs(a_i)
                    for js in refs.values():
                        for j in js:
                            ex_last_use[int(j)] = max(ex_last_use.get(int(j), -1), a_i)

            for c0 in range(0, ex_B, row_bs):
                c1 = min(ex_B, c0 + row_bs)
                sub_ids = ex_ids[c0:c1]
                sub_doms = ex_domains[c0:c1]
                eb = arch.embed(sub_ids)
                eh = arch.history_out(eb) if has_history else eb
                h0_cpu = eh.detach().cpu()
                del eb, eh

                if has_history:
                    chunk_hist: dict[int, torch.Tensor] = {0: h0_cpu}
                    del h0_cpu
                    try:
                        for app_idx, (l, _p) in enumerate(sched):
                            nxt_l = sched[app_idx + 1][0] if app_idx + 1 < len(sched) else None
                            with _ple_ctx([l], sub_ids):
                                layer_mod = prefetcher.build(l, nxt_l)
                                y_c = _run_layer_batched(
                                    layer_mod, l, chunk_hist, app_idx,
                                    record_routes=True,
                                    tok_ids=sub_ids,
                                    tok_domains=sub_doms,
                                )
                                del layer_mod
                            if ex_last_use.get(app_idx + 1, -1) > app_idx:
                                chunk_hist[app_idx + 1] = y_c
                            del y_c
                            for jk in [k for k in list(chunk_hist) if ex_last_use.get(k, -1) <= app_idx]:
                                chunk_hist.pop(jk, None)
                            _free_mem(dev, force=True)
                    finally:
                        chunk_hist.clear()
                else:
                    h_c: torch.Tensor | None = h0_cpu
                    del h0_cpu
                    try:
                        for app_idx, (l, _p) in enumerate(sched):
                            nxt_l = sched[app_idx + 1][0] if app_idx + 1 < len(sched) else None
                            with _ple_ctx([l], sub_ids):
                                layer_mod = prefetcher.build(l, nxt_l)
                                y_c = _run_layer_batched(
                                    layer_mod, l, {app_idx: h_c}, app_idx,
                                    record_routes=True,
                                    tok_ids=sub_ids,
                                    tok_domains=sub_doms,
                                )
                                del layer_mod
                            h_c = y_c
                            del y_c
                            _free_mem(dev, force=True)
                    finally:
                        h_c = None

        def _run_adaptive_routing_batches() -> None:
            """Stream disjoint balanced routing batches until tail coverage & Spearman stability converge."""
            nonlocal eff_route_rows
            if not (is_adaptive_route and need_clean_routes):
                return
            stopper = _AdaptiveRoutingStopper(n_experts=n_experts)
            should_stop, st_info = stopper.update(route_counts)
            if should_stop or adapt_extra_ids is None or int(adapt_extra_ids.shape[0]) <= 0:
                return
            n_pool = int(adapt_extra_ids.shape[0])
            cursor = 0
            batch_sz = max(1, ADAPTIVE_ROUTE_BATCH_ROWS)
            while not should_stop and cursor < n_pool:
                c1 = min(n_pool, cursor + batch_sz)
                _run_extra_routing_pass(adapt_extra_ids[cursor:c1], adapt_extra_domains[cursor:c1])
                eff_route_rows += (c1 - cursor)
                cursor = c1
                should_stop, st_info = stopper.update(route_counts)
            sp_str = f"{st_info['mean_spearman']:.4f}" if st_info["mean_spearman"] is not None else "n/a"
            reason = st_info["reason"] or "ceiling_or_pool_reached"
            print(
                f"[fitq auto_sensitivity] adaptive routing stopped ({reason}): "
                f"{eff_route_rows} rows, tail<10={st_info['tail_under_min_frac']:.1%}, spearman={sp_str}",
                file=sys.stderr,
                flush=True,
            )

        def _final_norm_from_hist(hist_map: Any) -> torch.Tensor:
            chunks: list[torch.Tensor] = []
            for r0 in range(0, B, row_bs):
                r1 = min(B, r0 + row_bs)
                xf = _pack_input_chunk(hist_map, len(sched), r0, r1)
                hn = arch.final(xf)
                chunks.append(hn.detach().cpu())
                del xf, hn
            return torch.cat(chunks, dim=0)

        # P0-3 + P1-4 + Live Bug #1: Compute regimes -> anchors -> round-robin balanced shard work!
        regimes = _layer_regimes(n_layers, arch, loop_passes=loop_passes)
        anchor_layers = _select_anchor_layers(n_layers, loop_passes=loop_passes, regimes=regimes)
        direct_layers = {0, 1}

        by_layer: dict[int, list[automap.AllocUnit]] = {}
        for u in units:
            by_layer.setdefault(u.layer, []).append(u)

        my_layers, my_anchor_layers, my_direct_uids, head_shard = _assign_shard_work(
            n_layers, units, anchor_layers, direct_layers, shard_idx, num_shards,
            schedule=sched, return_head_shard=True,
        )
        my_layers_set = set(my_layers)

        unit_iso_sq_by_domain: dict[str, dict[str, list[float]]] = {d: {} for d in domains}
        layer_iso_sq_by_domain: dict[str, dict[int, float]] = {d: {} for d in domains}
        layer_map_kl_by_domain: dict[str, dict[int, float]] = {d: {} for d in domains}
        sublayer_map_kl_by_domain: dict[str, dict[str, dict[int, float]]] = {d: {"attn": {}, "mlp": {}} for d in domains}
        direct_unit_kl_by_domain: dict[str, dict[str, float]] = {d: {} for d in domains}

        # P0-3 + Live Bug #1 + A1-P2-2 + Win #5 + T1.6: Dynamic host-RAM-bounded stores
        spill_dir = out_path / f".sens_spill_s{shard_idx}"
        hist_dir = out_path / f".sens_hist_s{shard_idx}"
        avail_ram = _available_host_ram_bytes()
        raw_env_cap = os.environ.get("FITQ_SENS_STREAM_RAM_CAP_BYTES")
        if raw_env_cap is not None and raw_env_cap.strip() != "":
            try:
                stream_ram_cap_bytes = max(0, int(raw_env_cap.strip()))
            except ValueError as e:
                raise AutoSensitivityError(
                    f"invalid FITQ_SENS_STREAM_RAM_CAP_BYTES={raw_env_cap!r}: expected non-negative integer bytes"
                ) from e
        else:
            stream_ram_cap_bytes = min(16 * (1 << 30), max(1 * (1 << 30), int(avail_ram * 0.30) // max(1, num_shards)))
        hist_ram_cap_bytes = max(2 * (1 << 30), (8 * (1 << 30)) // max(1, num_shards))
        q_cache_cap_bytes = max(2 * (1 << 30), (16 * (1 << 30)) // max(1, num_shards))
        stream_ram_bytes = 0
        spill_seq = 0

        def _store_stream(t: torch.Tensor) -> tuple[bool, Any]:
            nonlocal stream_ram_bytes, spill_seq
            t_bytes = int(t.numel()) * int(t.element_size())
            if stream_ram_bytes + t_bytes <= stream_ram_cap_bytes:
                stream_ram_bytes += t_bytes
                return (False, t)
            spill_dir.mkdir(parents=True, exist_ok=True)
            p = spill_dir / f"s{spill_seq}.bin"
            spill_seq += 1
            meta = _write_raw_tensor_bin(p, t)
            del t
            return (True, meta)

        def _load_stream(slot: tuple[bool, Any]) -> torch.Tensor:
            is_spilled, payload = slot
            if is_spilled:
                return _read_raw_tensor_slice(payload, 0, int(payload[1][0]))
            return payload

        def _load_stream_slice(slot: tuple[bool, Any], r0: int, r1: int) -> torch.Tensor:
            is_spilled, payload = slot
            if is_spilled:
                return _read_raw_tensor_slice(payload, r0, r1)
            return payload[r0:r1]

        def _update_stream(slot: tuple[bool, Any], new_t: torch.Tensor) -> tuple[bool, Any]:
            is_spilled, payload = slot
            if is_spilled:
                meta = _write_raw_tensor_bin(payload[0], new_t)
                del new_t
                return (True, meta)
            return (False, new_t)

        def _release_stream(slot: tuple[bool, Any]) -> None:
            nonlocal stream_ram_bytes
            is_spilled, payload = slot
            if is_spilled:
                Path(payload[0]).unlink(missing_ok=True)
            else:
                stream_ram_bytes = max(0, stream_ram_bytes - int(payload.numel()) * int(payload.element_size()))

        def _apply_whole_layer_quant_inplace(
            layer_mod,
            l: int,
            layer_pfx: str,
            layer_units: list[automap.AllocUnit],
            *,
            q_cache: _QuantCache | None = None,
            skip_pids: set[int] | None = None,
            matched_by_uid: dict[str, list[torch.nn.Parameter]] | None = None,
            store_in_qcache: bool = False,
        ) -> None:
            """Apply deterministic 5-bit rotated stand-in to all units of layer_mod in-place, reusing cached
            CPU/spilled stand-ins and in-place last-unit parameters (ZERO duplicate ``_rotated_standin_detail``)."""
            seen_pids: set[int] = set()
            for u in layer_units:
                params = (
                    matched_by_uid[u.uid]
                    if (matched_by_uid is not None and u.uid in matched_by_uid)
                    else _match_unit_params(layer_mod, l, layer_pfx, u, st=st)
                )
                u_seed = _unit_seed(u.uid, seed)
                for idx_p, p in enumerate(params):
                    pid = id(p)
                    if pid in seen_pids:
                        continue
                    seen_pids.add(pid)
                    if skip_pids is not None and pid in skip_pids:
                        continue
                    if q_cache is not None:
                        cached_q = q_cache.get(pid, p.device)
                        if cached_q is not None:
                            p.data.copy_(cached_q)
                            del cached_q
                            continue
                    q_w, _e, _n, _pe = _rotated_standin_detail(
                        p.data, bits=TRUNK_PROBE_BITS, seed=u_seed + idx_p * 17, rot_out=True, compute_dev=dev, inplace=True,
                    )
                    if q_w.data_ptr() != p.data.data_ptr():
                        p.data.copy_(q_w)
                    if store_in_qcache and q_cache is not None:
                        q_cache.put(pid, q_w)
                    del q_w

        def _order_probe_units(
            units_to_probe: list[automap.AllocUnit],
            matched_by_uid: dict[str, list[torch.nn.Parameter]],
            need_iso: bool,
            need_whole: bool,
            allow_keep_last: bool = True,
        ) -> tuple[list[automap.AllocUnit], bool]:
            """Order probe units so that when all layer units have disjoint params and a whole-layer probe follows,
            the largest unit runs last and stays quantized in-place on GPU (0 save/restore/cache for the largest
            tensor, e.g. MoE experts.gate_up)."""
            if not (allow_keep_last and need_iso and need_whole and units_to_probe):
                return list(units_to_probe), False
            seen: set[int] = set()
            for u in units_to_probe:
                for p in matched_by_uid[u.uid]:
                    pid = id(p)
                    if pid in seen:
                        return list(units_to_probe), False
                    seen.add(pid)
            # Place the single largest unit last so its quantized weights remain in-place on GPU
            best_i = max(
                range(len(units_to_probe)),
                key=lambda i: sum(int(p.numel()) * int(p.element_size()) for p in matched_by_uid[units_to_probe[i].uid]),
            )
            ordered = [u for i, u in enumerate(units_to_probe) if i != best_i] + [units_to_probe[best_i]]
            return ordered, True

        # Embed tokens once (skipped on clean-cache hit!)
        h_embed_cpu: torch.Tensor | None = None
        if clean_reader is None:
            h_chunks_embed: list[torch.Tensor] = []
            for r0 in range(0, B, row_bs):
                r1 = min(B, r0 + row_bs)
                eb = arch.embed(ids[r0:r1])
                eh = arch.history_out(eb) if has_history else eb
                h_chunks_embed.append(eh.detach().cpu())
                del eb, eh
            h_embed_cpu = torch.cat(h_chunks_embed, dim=0)
            del h_chunks_embed

        final_eval_items: list[tuple[str, int | str, torch.Tensor]] = []
        clean_entries_written: dict[str, dict[str, Any]] = {}

        if not is_looped and not has_history:
            # P0-3 + Live Bug #1 + T1.6: Single fused sweep for non-looped models with prefetch, zero-duplicate
            # stand-in quantization, attention-skip for MLP/expert probes, and optional shared clean-pass cache!
            fused_streams: list[list[Any]] = []  # [kind, key, slot]
            h_extra_cpu: torch.Tensor | None = None
            defer_extra_routes = False
            if clean_reader is not None:
                first_stream_layer = min(
                    [l for l in my_anchor_layers] + [u.layer for u in units if u.uid in my_direct_uids],
                    default=n_layers,
                )
                layers_to_run = [l for l in range(n_layers) if (l in my_layers_set) or (l >= first_stream_layer)]
                h_cur_cpu = None
            else:
                layers_to_run = list(range(n_layers))
                h_cur_cpu = h_embed_cpu
                if write_clean_cache and cache_path is not None and h_cur_cpu is not None:
                    clean_entries_written["0"] = _write_clean_bin(cache_path, "h000.bin", h_cur_cpu)
                if need_clean_routes and extra_route_ids is not None and int(extra_route_ids.shape[0]) > 0:
                    row_b_est = (
                        int(h_cur_cpu[0].numel()) * int(h_cur_cpu.element_size())
                        if (h_cur_cpu is not None and h_cur_cpu.shape[0] > 0)
                        else 0
                    )
                    est_extra_b = int(extra_route_ids.shape[0]) * row_b_est
                    fuse_extra_cap = max(512 << 20, min(2 << 30, stream_ram_cap_bytes // 2))
                    if est_extra_b <= fuse_extra_cap:
                        ex_chunks: list[torch.Tensor] = []
                        ex_B_n = int(extra_route_ids.shape[0])
                        for r0 in range(0, ex_B_n, row_bs):
                            r1 = min(ex_B_n, r0 + row_bs)
                            eb = arch.embed(extra_route_ids[r0:r1])
                            ex_chunks.append(eb.detach().cpu())
                            del eb
                        h_extra_cpu = torch.cat(ex_chunks, dim=0)
                        del ex_chunks
                    else:
                        defer_extra_routes = True
            del h_embed_cpu

            for pos_l, l in enumerate(layers_to_run):
                nxt_l = layers_to_run[pos_l + 1] if pos_l + 1 < len(layers_to_run) else None
                ple_ids = (ids, extra_route_ids) if (h_extra_cpu is not None and extra_route_ids is not None) else (ids,)
                with _ple_ctx([l], *ple_ids):
                    layer_mod = prefetcher.build(l, nxt_l)
                    layer_units = by_layer.get(l, [])
                    need_iso = (not clean_only) and (l in my_layers_set)
                    need_direct_here = [] if clean_only else [u for u in layer_units if u.uid in my_direct_uids]
                    need_anchor_here = (not clean_only) and (l in my_anchor_layers)
                    need_probe_here = bool(need_iso or need_direct_here)
                    need_whole = bool(need_iso or need_anchor_here)
                    attn_memo = _AttnMemo(layer_mod, dev=dev) if need_probe_here else None

                    if clean_reader is not None:
                        h_cur_cpu = clean_reader.get_full(l)
                        h_out_cpu = clean_reader.get_full(l + 1)
                        h_cur_run = (
                            h_cur_cpu.to(dev, dtype)
                            if (dev.type == "cuda"
                                and int(h_cur_cpu.numel()) * int(h_cur_cpu.element_size())
                                <= min(512 << 20, _vram_budget_bytes(dev, reserve_gib=4.0)))
                            else h_cur_cpu
                        )
                    else:
                        h_cur_run = (
                            h_cur_cpu.to(dev, dtype)
                            if (dev.type == "cuda"
                                and (need_probe_here or need_whole)
                                and int(h_cur_cpu.numel()) * int(h_cur_cpu.element_size())
                                <= min(512 << 20, _vram_budget_bytes(dev, reserve_gib=4.0)))
                            else h_cur_cpu
                        )
                        h_out_cpu = _run_layer_batched(
                            layer_mod, l, {l: h_cur_run}, l,
                            record_routes=need_clean_routes,
                            attn_memo=attn_memo,
                            attn_mode="record" if attn_memo is not None else "off",
                        )
                        if write_clean_cache and cache_path is not None:
                            clean_entries_written[str(l + 1)] = _write_clean_bin(
                                cache_path, f"h{l + 1:03d}.bin", h_out_cpu
                            )
                        if h_extra_cpu is not None and extra_route_ids is not None:
                            h_extra_next = _run_layer_batched(
                                layer_mod, l, {l: h_extra_cpu}, l,
                                record_routes=True,
                                attn_memo=None,
                                attn_mode="off",
                                tok_ids=extra_route_ids,
                                tok_domains=extra_route_domains,
                            )
                            del h_extra_cpu
                            h_extra_cpu = h_extra_next
                            del h_extra_next

                    # Advance all earlier perturbed streams through clean layer_mod BEFORE perturbing it!
                    for st_item in fused_streams:
                        cur_h = _load_stream(st_item[2])
                        nxt_h = _run_layer_batched(layer_mod, l, {l: cur_h}, l, record_routes=False)
                        del cur_h
                        st_item[2] = _update_stream(st_item[2], nxt_h)
                        del nxt_h

                    if need_iso or need_direct_here or need_anchor_here:
                        layer_pfx = arch.layer_prefix(l)
                        y0_norm = h_out_cpu.float().reshape(B, -1).norm(dim=-1).clamp_min(1e-12) if need_iso else None
                        units_to_probe = layer_units if need_iso else need_direct_here
                        attn_sub_units = [u for u in layer_units if _sublayer_of_role(u.role) == "attn"]
                        mlp_sub_units = [u for u in layer_units if _sublayer_of_role(u.role) == "mlp"]
                        need_submap = bool(need_anchor_here and attn_sub_units and mlp_sub_units)
                        matched_by_uid = {
                            u.uid: _match_unit_params(layer_mod, l, layer_pfx, u, st=st)
                            for u in (layer_units if (need_iso or need_submap) else units_to_probe)
                        }
                        probe_order, keep_last_inplace = _order_probe_units(
                            units_to_probe, matched_by_uid, need_iso, need_whole, allow_keep_last=not need_submap
                        )
                        q_cache = (
                            _QuantCache(
                                spill_dir / f"qcache_l{l}",
                                mem_cap_bytes=q_cache_cap_bytes,
                                vram_dev=dev,
                                vram_cap_bytes=_vram_budget_bytes(dev, reserve_gib=6.0),
                            )
                            if (need_whole and (probe_order or need_submap))
                            else None
                        )
                        already_q_pids: set[int] = set()
                        single_unit_y_q: torch.Tensor | None = None

                        try:
                            for idx_u, u in enumerate(probe_order):
                                is_last_keep = keep_last_inplace and (idx_u == len(probe_order) - 1)
                                params = matched_by_uid[u.uid]
                                want_re = bool(need_iso and is_moe and n_experts > 0 and u.role == "experts")
                                saved = None if is_last_keep else _save_params(params, dev)
                                orig_re_w = (
                                    saved[0]
                                    if (want_re and saved is not None and len(saved) == 1)
                                    else (_save_params(params, dev)[0] if (want_re and len(params) == 1) else None)
                                )
                                tot_err_sq = 0.0
                                tot_norm_sq = 0.0
                                u_seed = _unit_seed(u.uid, seed)
                                for idx_p, p in enumerate(params):
                                    q_w, err_sq, norm_sq, per_exp_err = _rotated_standin_detail(
                                        p.data, bits=TRUNK_PROBE_BITS, seed=u_seed + idx_p * 17, rot_out=True, compute_dev=dev, inplace=True,
                                    )
                                    if q_w.data_ptr() != p.data.data_ptr():
                                        p.data.copy_(q_w)
                                    if q_cache is not None and not is_last_keep:
                                        q_cache.put(id(p), q_w)
                                    if is_last_keep:
                                        already_q_pids.add(id(p))
                                    del q_w
                                    tot_err_sq += err_sq
                                    tot_norm_sq += norm_sq
                                    if need_iso and u.role == "experts" and per_exp_err is not None and len(per_exp_err) == n_experts:
                                        expert_errors[u.uid] = per_exp_err

                                re_ctx = _make_routed_energy_ctx(layer_mod, l, u, params, orig_re_w) if want_re else None
                                pure_mlp = attn_memo is not None and attn_memo.is_pure_mlp(params)
                                if pure_mlp and attn_memo.has_app(l):
                                    a_mode = "replay"
                                elif pure_mlp and attn_memo.can_record(l):
                                    a_mode = "record"
                                else:
                                    a_mode = "off"
                                y_q = _run_layer_batched(
                                    layer_mod, l, {l: h_cur_run}, l, record_routes=False,
                                    attn_memo=attn_memo if pure_mlp else None, attn_mode=a_mode,
                                    routed_energy_ctx=re_ctx,
                                )
                                _record_routed_energy(re_ctx, l, u.uid)
                                del re_ctx, orig_re_w
                                if need_iso and y0_norm is not None:
                                    diff_norm = (y_q.float() - h_out_cpu.float()).reshape(B, -1).norm(dim=-1)
                                    iso_app = (diff_norm / y0_norm).double()
                                    if not bool(torch.isfinite(iso_app).all()):
                                        raise AutoSensitivityError(f"non-finite isolated error on {u.uid}")
                                    iso_sq_per_row = iso_app.pow(2).tolist()
                                    frob_mse = (tot_err_sq / tot_norm_sq) if tot_norm_sq > 0.0 else WIDTH_MSE["t5"]
                                    for d, r_idxs in dom_rows.items():
                                        d_iso_sq = sum(iso_sq_per_row[r] for r in r_idxs) / float(len(r_idxs))
                                        unit_iso_sq_by_domain[d][u.uid] = [d_iso_sq, frob_mse]

                                if u.uid in my_direct_uids:
                                    fused_streams.append(["direct", u.uid, _store_stream(y_q)])
                                if is_last_keep and len(layer_units) == 1:
                                    single_unit_y_q = y_q
                                else:
                                    del y_q

                                if saved is not None:
                                    _restore_params(params, saved, dev)
                                    del saved

                            if need_whole:
                                if single_unit_y_q is not None:
                                    y_ql = single_unit_y_q
                                    single_unit_y_q = None
                                elif need_submap:
                                    # Sublayer-isolated anchor probes (MLP-only & Attn-only) before whole-layer map,
                                    # reusing q_cache with ZERO duplicate stand-in computations.
                                    mlp_params_all = [
                                        p for u_m in mlp_sub_units for p in matched_by_uid[u_m.uid]
                                    ]
                                    saved_mlp = _save_params(mlp_params_all, dev)
                                    _apply_whole_layer_quant_inplace(
                                        layer_mod, l, layer_pfx, mlp_sub_units,
                                        q_cache=q_cache, skip_pids=already_q_pids,
                                        matched_by_uid=matched_by_uid, store_in_qcache=True,
                                    )
                                    all_pure_mlp = attn_memo is not None and attn_memo.is_pure_mlp(mlp_params_all)
                                    y_q_mlp = _run_layer_batched(
                                        layer_mod, l, {l: h_cur_run}, l, record_routes=False,
                                        attn_memo=attn_memo if all_pure_mlp else None,
                                        attn_mode="replay" if (all_pure_mlp and attn_memo.has_app(l)) else "off",
                                    )
                                    fused_streams.append(["submap", (l, "mlp"), _store_stream(y_q_mlp)])
                                    del y_q_mlp
                                    _restore_params(mlp_params_all, saved_mlp, dev)
                                    del saved_mlp

                                    _apply_whole_layer_quant_inplace(
                                        layer_mod, l, layer_pfx, attn_sub_units,
                                        q_cache=q_cache, skip_pids=already_q_pids,
                                        matched_by_uid=matched_by_uid, store_in_qcache=True,
                                    )
                                    y_q_attn = _run_layer_batched(layer_mod, l, {l: h_cur_run}, l, record_routes=False)
                                    fused_streams.append(["submap", (l, "attn"), _store_stream(y_q_attn)])
                                    del y_q_attn

                                    # Apply cached mlp_sub_units on top of already-quantized attn_sub_units -> whole layer
                                    _apply_whole_layer_quant_inplace(
                                        layer_mod, l, layer_pfx, mlp_sub_units,
                                        q_cache=q_cache, skip_pids=already_q_pids,
                                        matched_by_uid=matched_by_uid,
                                    )
                                    y_ql = _run_layer_batched(layer_mod, l, {l: h_cur_run}, l, record_routes=False)
                                else:
                                    _apply_whole_layer_quant_inplace(
                                        layer_mod, l, layer_pfx, layer_units,
                                        q_cache=q_cache, skip_pids=already_q_pids, matched_by_uid=matched_by_uid,
                                    )
                                    y_ql = _run_layer_batched(layer_mod, l, {l: h_cur_run}, l, record_routes=False)
                                if need_iso and y0_norm is not None:
                                    diff_norm_l = (y_ql.float() - h_out_cpu.float()).reshape(B, -1).norm(dim=-1)
                                    iso_l = (diff_norm_l / y0_norm).double()
                                    if not bool(torch.isfinite(iso_l).all()):
                                        raise AutoSensitivityError(f"non-finite whole-layer isolated error on layer {l}")
                                    layer_iso_sq_per_row = iso_l.pow(2).tolist()
                                    for d, r_idxs in dom_rows.items():
                                        layer_iso_sq_by_domain[d][l] = sum(layer_iso_sq_per_row[r] for r in r_idxs) / float(len(r_idxs))
                                if need_anchor_here:
                                    fused_streams.append(["map", l, _store_stream(y_ql)])
                                del y_ql
                        finally:
                            if q_cache is not None:
                                q_cache.clear()
                            if attn_memo is not None:
                                attn_memo.clear()
                        del y0_norm

                    del h_cur_run
                    if clean_reader is not None:
                        del h_cur_cpu, h_out_cpu
                        h_cur_cpu = None
                    else:
                        del h_cur_cpu
                        h_cur_cpu = h_out_cpu
                    # Drop every loop local that can still reference this layer's parameters / module (param lists,
                    # saved originals, memo / quant caches): otherwise the old layer stays alive while the next one is
                    # built (two ~8 GB MoE layers on a 16 GiB card).
                    matched_by_uid = params = p = saved = attn_memo = q_cache = None
                    probe_order = units_to_probe = mlp_params_all = saved_mlp = single_unit_y_q = None
                    del layer_mod
                # layer modules sit in reference cycles (patched forwards bound to their own module): always collect
                # before the next layer is built, or two layers can coexist on a 16 GiB card
                _free_mem(dev, force=True)

            if h_extra_cpu is not None:
                del h_extra_cpu
            if clean_reader is not None:
                if is_moe and n_experts > 0 and shard_idx == 0:
                    route_counts = clean_reader.route_counts or {}
                    total_routed = sum(sum(cnts) for dom_map in route_counts.values() for cnts in dom_map.values())
                    if total_routed <= 0:
                        raise AutoSensitivityError(
                            "MoE route_counts captured 0 routed tokens in clean cache "
                            "(router/experts hook matched no routing indices)"
                        )
                h_final_norm_cpu = clean_reader.get_final_norm()
            else:
                if defer_extra_routes and extra_route_ids is not None:
                    _run_extra_routing_pass(extra_route_ids, extra_route_domains)
                _run_adaptive_routing_batches()
                if need_clean_routes:
                    total_routed = sum(sum(cnts) for dom_map in route_counts.values() for cnts in dom_map.values())
                    if total_routed <= 0:
                        raise AutoSensitivityError(
                            "MoE route_counts captured 0 routed tokens during clean reference pass "
                            "(router/experts hook matched no routing indices)"
                        )
                h_final_norm_cpu = _final_norm_from_hist({len(sched): h_cur_cpu})
                del h_cur_cpu
                if write_clean_cache and cache_path is not None:
                    fn_meta = _write_clean_bin(cache_path, "h_final_norm.bin", h_final_norm_cpu)
                    atomic_write_json(
                        cache_path / "clean_meta.json",
                        {
                            "signature": clean_sig,
                            "entries": clean_entries_written,
                            "final_norm": fn_meta,
                            "route_counts": route_counts if (is_moe and n_experts > 0) else None,
                            "route_rows_used": int(eff_route_rows),
                        },
                        indent=2,
                        sort_keys=True,
                        trailing_newline=True,
                    )
                    if clean_only:
                        if route_counts:
                            _check_cold_expert_coverage(route_counts, n_layers=n_layers, n_experts=n_experts)
                        prefetcher.clear_cache()
                        _free_mem(dev, force=True)
                        return {"path": str(cache_path / "clean_meta.json"), "clean_only": True}
                if shard_idx != 0:
                    route_counts = {}

            for kind, key, slot in fused_streams:
                end_h = _load_stream(slot)
                hn_end = _final_norm_from_hist({len(sched): end_h})
                del end_h
                _release_stream(slot)
                final_eval_items.append((kind, key, hn_end))
            fused_streams.clear()
            _free_mem(dev)
        else:
            # Live Bug #1 + T1.6: Looped / history models with disk-spilling FP32 _HistStore (or shared clean cache),
            # prefetch, zero-duplicate stand-in quantization, attention-skip for MLP/expert probes, and balanced shards!
            if clean_reader is not None:
                hist_store = clean_reader
                if is_moe and n_experts > 0 and shard_idx == 0:
                    route_counts = clean_reader.route_counts or {}
                    total_routed = sum(sum(cnts) for dom_map in route_counts.values() for cnts in dom_map.values())
                    if total_routed <= 0:
                        raise AutoSensitivityError(
                            "MoE route_counts captured 0 routed tokens in clean cache "
                            "(router/experts hook matched no routing indices)"
                        )
                h_final_norm_cpu = clean_reader.get_final_norm()
            else:
                hist_store = _HistStore(hist_dir, mem_cap_bytes=hist_ram_cap_bytes)
                hist_store.put(0, h_embed_cpu)
                if write_clean_cache and cache_path is not None and h_embed_cpu is not None:
                    clean_entries_written["0"] = _write_clean_bin(cache_path, "h000.bin", h_embed_cpu)
                del h_embed_cpu
                for app_idx, (l, _p) in enumerate(sched):
                    nxt_l = sched[app_idx + 1][0] if app_idx + 1 < len(sched) else None
                    with _ple_ctx([l]):
                        layer_mod = prefetcher.build(l, nxt_l)
                        y_clean = _run_layer_batched(layer_mod, l, hist_store, app_idx, record_routes=need_clean_routes)
                        hist_store.put(app_idx + 1, y_clean)
                        if write_clean_cache and cache_path is not None:
                            clean_entries_written[str(app_idx + 1)] = _write_clean_bin(
                                cache_path, f"h{app_idx + 1:03d}.bin", y_clean
                            )
                        del y_clean
                    del layer_mod
                    _free_mem(dev, force=True)

                if need_clean_routes and extra_route_ids is not None and int(extra_route_ids.shape[0]) > 0:
                    _run_extra_routing_pass(extra_route_ids, extra_route_domains)
                _run_adaptive_routing_batches()

                if need_clean_routes:
                    total_routed = sum(sum(cnts) for dom_map in route_counts.values() for cnts in dom_map.values())
                    if total_routed <= 0:
                        raise AutoSensitivityError(
                            "MoE route_counts captured 0 routed tokens during clean reference pass "
                            "(router/experts hook matched no routing indices)"
                        )

                h_final_norm_cpu = _final_norm_from_hist(hist_store)
                if write_clean_cache and cache_path is not None:
                    fn_meta = _write_clean_bin(cache_path, "h_final_norm.bin", h_final_norm_cpu)
                    atomic_write_json(
                        cache_path / "clean_meta.json",
                        {
                            "signature": clean_sig,
                            "entries": clean_entries_written,
                            "final_norm": fn_meta,
                            "route_counts": route_counts if (is_moe and n_experts > 0) else None,
                            "route_rows_used": int(eff_route_rows),
                        },
                        indent=2,
                        sort_keys=True,
                        trailing_newline=True,
                    )
                    if clean_only:
                        if route_counts:
                            _check_cold_expert_coverage(route_counts, n_layers=n_layers, n_experts=n_experts)
                        prefetcher.clear_cache()
                        _free_mem(dev, force=True)
                        return {"path": str(cache_path / "clean_meta.json"), "clean_only": True}
                if shard_idx != 0:
                    route_counts = {}

            _free_mem(dev)

            # Precompute last consumer app for every history index so stream overrides are evicted ASAP!
            last_use: dict[int, int] = {}
            if has_history:
                for a_i in range(len(sched) + 1):
                    refs = arch.history_refs(a_i)
                    for js in refs.values():
                        for j in js:
                            last_use[int(j)] = max(last_use.get(int(j), -1), a_i)
            else:
                for a_i in range(len(sched)):
                    last_use[a_i] = a_i
                last_use[len(sched)] = len(sched)

            direct_layers_needed = {u.layer for u in units if u.uid in my_direct_uids}
            layers_to_visit = sorted(my_layers_set | my_anchor_layers | direct_layers_needed)
            # Each entry: dict(kind, key, layer, unit, start_app, overrides={app_out: stream_slot})
            looped_streams: list[dict[str, Any]] = []

            for pos_v, l in enumerate(layers_to_visit):
                nxt_v = layers_to_visit[pos_v + 1] if pos_v + 1 < len(layers_to_visit) else None
                with _ple_ctx([l]):
                    layer_mod = prefetcher.build(l, nxt_v)
                    layer_pfx = arch.layer_prefix(l)
                    l_apps = apps_of.get(l, [l])
                    layer_units = by_layer.get(l, [])
                    need_iso = l in my_layers_set
                    need_anchor_here = l in my_anchor_layers
                    need_whole = bool(need_iso or need_anchor_here)
                    units_to_probe = layer_units if need_iso else [u for u in layer_units if u.uid in my_direct_uids]
                    attn_sub_units = [u for u in layer_units if _sublayer_of_role(u.role) == "attn"]
                    mlp_sub_units = [u for u in layer_units if _sublayer_of_role(u.role) == "mlp"]
                    need_submap = bool(need_anchor_here and attn_sub_units and mlp_sub_units)
                    matched_by_uid = {
                        u.uid: _match_unit_params(layer_mod, l, layer_pfx, u, st=st)
                        for u in (layer_units if (need_iso or need_submap) else units_to_probe)
                    }
                    probe_order, keep_last_inplace = _order_probe_units(
                        units_to_probe, matched_by_uid, need_iso, need_whole, allow_keep_last=not need_submap
                    )
                    attn_memo = _AttnMemo(layer_mod, dev=dev) if probe_order else None
                    q_cache = (
                        _QuantCache(
                            spill_dir / f"qcache_l{l}",
                            mem_cap_bytes=q_cache_cap_bytes,
                            vram_dev=dev,
                            vram_cap_bytes=_vram_budget_bytes(dev, reserve_gib=6.0),
                        )
                        if (need_whole and (probe_order or need_submap))
                        else None
                    )
                    already_q_pids: set[int] = set()

                    y0_by_app: dict[int, torch.Tensor] = {}
                    y0_norms_by_app: dict[int, torch.Tensor] = {}
                    if need_iso:
                        for app_idx in l_apps:
                            y0 = hist_store.get_full(app_idx + 1)
                            y0_by_app[app_idx] = y0
                            y0_norms_by_app[app_idx] = y0.float().reshape(B, -1).norm(dim=-1).clamp_min(1e-12)

                    try:
                        for idx_u, u in enumerate(probe_order):
                            is_last_keep = keep_last_inplace and (idx_u == len(probe_order) - 1)
                            params = matched_by_uid[u.uid]
                            want_re = bool(need_iso and is_moe and n_experts > 0 and u.role == "experts")
                            saved = None if is_last_keep else _save_params(params, dev)
                            orig_re_w = (
                                saved[0]
                                if (want_re and saved is not None and len(saved) == 1)
                                else (_save_params(params, dev)[0] if (want_re and len(params) == 1) else None)
                            )
                            tot_err_sq = 0.0
                            tot_norm_sq = 0.0
                            u_seed = _unit_seed(u.uid, seed)
                            for idx_p, p in enumerate(params):
                                q_w, err_sq, norm_sq, per_exp_err = _rotated_standin_detail(
                                    p.data, bits=TRUNK_PROBE_BITS, seed=u_seed + idx_p * 17, rot_out=True, compute_dev=dev, inplace=True,
                                )
                                if q_w.data_ptr() != p.data.data_ptr():
                                    p.data.copy_(q_w)
                                if q_cache is not None and not is_last_keep:
                                    q_cache.put(id(p), q_w)
                                if is_last_keep:
                                    already_q_pids.add(id(p))
                                del q_w
                                tot_err_sq += err_sq
                                tot_norm_sq += norm_sq
                                if need_iso and u.role == "experts" and per_exp_err is not None and len(per_exp_err) == n_experts:
                                    expert_errors[u.uid] = per_exp_err

                            apps_run = l_apps if need_iso else [l_apps[0]]
                            iso_sq_accum = torch.zeros(B, dtype=torch.float64)
                            first_y_q: torch.Tensor | None = None
                            re_ctx = _make_routed_energy_ctx(layer_mod, l, u, params, orig_re_w) if want_re else None
                            pure_mlp = attn_memo is not None and attn_memo.is_pure_mlp(params)
                            for app_idx in apps_run:
                                if pure_mlp and attn_memo.has_app(app_idx):
                                    a_mode = "replay"
                                elif pure_mlp and attn_memo.can_record(app_idx):
                                    a_mode = "record"
                                else:
                                    a_mode = "off"
                                y_q = _run_layer_batched(
                                    layer_mod, l, hist_store, app_idx, record_routes=False,
                                    attn_memo=attn_memo if pure_mlp else None, attn_mode=a_mode,
                                    routed_energy_ctx=re_ctx,
                                )
                                if first_y_q is None:
                                    first_y_q = y_q
                                if need_iso:
                                    diff_norm = (y_q.float() - y0_by_app[app_idx].float()).reshape(B, -1).norm(dim=-1)
                                    iso_app = (diff_norm / y0_norms_by_app[app_idx]).double()
                                    if not bool(torch.isfinite(iso_app).all()):
                                        raise AutoSensitivityError(f"non-finite isolated error on {u.uid}")
                                    iso_sq_accum += iso_app.pow(2)
                                if y_q is not first_y_q:
                                    del y_q
                            _record_routed_energy(re_ctx, l, u.uid)
                            del re_ctx, orig_re_w
                            if need_iso:
                                iso_sq_per_row = (iso_sq_accum / float(len(l_apps))).tolist()
                                frob_mse = (tot_err_sq / tot_norm_sq) if tot_norm_sq > 0.0 else WIDTH_MSE["t5"]
                                for d, r_idxs in dom_rows.items():
                                    d_iso_sq = sum(iso_sq_per_row[r] for r in r_idxs) / float(len(r_idxs))
                                    unit_iso_sq_by_domain[d][u.uid] = [d_iso_sq, frob_mse]

                            if u.uid in my_direct_uids and first_y_q is not None:
                                looped_streams.append({
                                    "kind": "direct",
                                    "key": u.uid,
                                    "layer": l,
                                    "unit": u,
                                    "start_app": l_apps[0],
                                    "overrides": {l_apps[0] + 1: _store_stream(first_y_q)},
                                })
                            if first_y_q is not None:
                                del first_y_q

                            if saved is not None:
                                _restore_params(params, saved, dev)
                                del saved

                        if need_whole:
                            if need_submap:
                                mlp_params_all = [p for u_m in mlp_sub_units for p in matched_by_uid[u_m.uid]]
                                saved_mlp = _save_params(mlp_params_all, dev)
                                _apply_whole_layer_quant_inplace(
                                    layer_mod, l, layer_pfx, mlp_sub_units,
                                    q_cache=q_cache, skip_pids=already_q_pids,
                                    matched_by_uid=matched_by_uid, store_in_qcache=True,
                                )
                                all_pure_mlp = attn_memo is not None and attn_memo.is_pure_mlp(mlp_params_all)
                                y_q_mlp0 = _run_layer_batched(
                                    layer_mod, l, hist_store, l_apps[0], record_routes=False,
                                    attn_memo=attn_memo if all_pure_mlp else None,
                                    attn_mode="replay" if (all_pure_mlp and attn_memo.has_app(l_apps[0])) else "off",
                                )
                                looped_streams.append({
                                    "kind": "submap",
                                    "key": (l, "mlp"),
                                    "layer": l,
                                    "sublayer": "mlp",
                                    "unit": None,
                                    "start_app": l_apps[0],
                                    "overrides": {l_apps[0] + 1: _store_stream(y_q_mlp0)},
                                })
                                del y_q_mlp0
                                _restore_params(mlp_params_all, saved_mlp, dev)
                                del saved_mlp

                                _apply_whole_layer_quant_inplace(
                                    layer_mod, l, layer_pfx, attn_sub_units,
                                    q_cache=q_cache, skip_pids=already_q_pids,
                                    matched_by_uid=matched_by_uid, store_in_qcache=True,
                                )
                                y_q_attn0 = _run_layer_batched(layer_mod, l, hist_store, l_apps[0], record_routes=False)
                                looped_streams.append({
                                    "kind": "submap",
                                    "key": (l, "attn"),
                                    "layer": l,
                                    "sublayer": "attn",
                                    "unit": None,
                                    "start_app": l_apps[0],
                                    "overrides": {l_apps[0] + 1: _store_stream(y_q_attn0)},
                                })
                                del y_q_attn0

                                _apply_whole_layer_quant_inplace(
                                    layer_mod, l, layer_pfx, mlp_sub_units,
                                    q_cache=q_cache, skip_pids=already_q_pids,
                                    matched_by_uid=matched_by_uid,
                                )
                            else:
                                _apply_whole_layer_quant_inplace(
                                    layer_mod, l, layer_pfx, layer_units,
                                    q_cache=q_cache, skip_pids=already_q_pids, matched_by_uid=matched_by_uid,
                                )
                            apps_run_l = l_apps if need_iso else [l_apps[0]]
                            layer_iso_sq_accum = torch.zeros(B, dtype=torch.float64)
                            first_layer_y_q: torch.Tensor | None = None
                            for app_idx in apps_run_l:
                                y_ql = _run_layer_batched(layer_mod, l, hist_store, app_idx, record_routes=False)
                                if first_layer_y_q is None:
                                    first_layer_y_q = y_ql
                                if need_iso:
                                    diff_norm = (y_ql.float() - y0_by_app[app_idx].float()).reshape(B, -1).norm(dim=-1)
                                    iso_l = (diff_norm / y0_norms_by_app[app_idx]).double()
                                    if not bool(torch.isfinite(iso_l).all()):
                                        raise AutoSensitivityError(f"non-finite whole-layer isolated error on layer {l}")
                                    layer_iso_sq_accum += iso_l.pow(2)
                                if y_ql is not first_layer_y_q:
                                    del y_ql
                            if need_iso:
                                layer_iso_sq_per_row = (layer_iso_sq_accum / float(len(l_apps))).tolist()
                                for d, r_idxs in dom_rows.items():
                                    layer_iso_sq_by_domain[d][l] = sum(layer_iso_sq_per_row[r] for r in r_idxs) / float(len(r_idxs))

                            if need_anchor_here and first_layer_y_q is not None:
                                looped_streams.append({
                                    "kind": "map",
                                    "key": l,
                                    "layer": l,
                                    "unit": None,
                                    "start_app": l_apps[0],
                                    "overrides": {l_apps[0] + 1: _store_stream(first_layer_y_q)},
                                })
                            if first_layer_y_q is not None:
                                del first_layer_y_q
                    finally:
                        if q_cache is not None:
                            q_cache.clear()
                        if attn_memo is not None:
                            attn_memo.clear()

                    del layer_mod, y0_by_app, y0_norms_by_app
                _free_mem(dev, force=True)

            # Live Bug #1: ONE single fused downstream sweep over app = min_start+1 .. len(sched)-1!
            # Every downstream layer application is built AT MOST ONCE across all assigned direct + anchor streams!
            if looped_streams:
                min_start = min(int(st_s["start_app"]) for st_s in looped_streams)
                active_apps = [
                    app2 for app2 in range(min_start + 1, len(sched))
                    if any(int(st_s["start_app"]) < app2 for st_s in looped_streams)
                ]
                for pos_a, app2 in enumerate(active_apps):
                    l2, _p2 = sched[app2]
                    nxt_l2 = sched[active_apps[pos_a + 1]][0] if pos_a + 1 < len(active_apps) else None
                    active = [st_s for st_s in looped_streams if int(st_s["start_app"]) < app2]
                    clean_st = [st_s for st_s in active if int(st_s["layer"]) != l2]
                    same_direct = [st_s for st_s in active if int(st_s["layer"]) == l2 and st_s["kind"] == "direct"]
                    same_submap = [st_s for st_s in active if int(st_s["layer"]) == l2 and st_s["kind"] == "submap"]
                    same_map = [st_s for st_s in active if int(st_s["layer"]) == l2 and st_s["kind"] == "map"]

                    with _ple_ctx([l2]):
                        lm2 = prefetcher.build(l2, nxt_l2)
                        # 1) All streams whose perturbed layer != l2 share clean lm2!
                        for st_s in clean_st:
                            ov_h = _OverlayHist(hist_store, st_s["overrides"], _load_stream_slice)
                            nxt_h = _run_layer_batched(lm2, l2, ov_h, app2, record_routes=False)
                            st_s["overrides"][app2 + 1] = _store_stream(nxt_h)
                            del nxt_h

                        # 2) Any direct-unit stream whose own layer l2 repeats (save/restore single unit on CPU)
                        if same_direct:
                            lpfx2 = arch.layer_prefix(l2)
                            for st_s in same_direct:
                                u_s = st_s["unit"]
                                params_s = _match_unit_params(lm2, l2, lpfx2, u_s, st=st)
                                saved_s = _save_params(params_s, dev)
                                u_seed_s = _unit_seed(u_s.uid, seed)
                                for idx_p, p in enumerate(params_s):
                                    q_w, _e, _n, _pe = _rotated_standin_detail(
                                        p.data, bits=TRUNK_PROBE_BITS, seed=u_seed_s + idx_p * 17, rot_out=True, compute_dev=dev, inplace=True,
                                    )
                                    if q_w.data_ptr() != p.data.data_ptr():
                                        p.data.copy_(q_w)
                                    del q_w
                                ov_h = _OverlayHist(hist_store, st_s["overrides"], _load_stream_slice)
                                nxt_h = _run_layer_batched(lm2, l2, ov_h, app2, record_routes=False)
                                st_s["overrides"][app2 + 1] = _store_stream(nxt_h)
                                del nxt_h
                                _restore_params(params_s, saved_s, dev)
                                del saved_s

                        # 2b) Any sublayer-map anchor stream whose own layer l2 repeats
                        if same_submap:
                            lpfx2 = arch.layer_prefix(l2)
                            l2_units = by_layer.get(l2, [])
                            for sb_name in ("mlp", "attn"):
                                sb_streams = [st_s for st_s in same_submap if st_s.get("sublayer") == sb_name]
                                if not sb_streams:
                                    continue
                                sb_units = [u for u in l2_units if _sublayer_of_role(u.role) == sb_name]
                                sb_params = [p for u in sb_units for p in _match_unit_params(lm2, l2, lpfx2, u, st=st)]
                                saved_sb = _save_params(sb_params, dev)
                                _apply_whole_layer_quant_inplace(lm2, l2, lpfx2, sb_units)
                                for st_s in sb_streams:
                                    ov_h = _OverlayHist(hist_store, st_s["overrides"], _load_stream_slice)
                                    nxt_h = _run_layer_batched(lm2, l2, ov_h, app2, record_routes=False)
                                    st_s["overrides"][app2 + 1] = _store_stream(nxt_h)
                                    del nxt_h
                                _restore_params(sb_params, saved_sb, dev)
                                del saved_sb

                        # 3) Whole-layer map anchor stream whose own layer l2 repeats (in-place, lm2 deleted right after!)
                        if same_map:
                            _apply_whole_layer_quant_inplace(lm2, l2, arch.layer_prefix(l2), by_layer.get(l2, []))
                            for st_s in same_map:
                                ov_h = _OverlayHist(hist_store, st_s["overrides"], _load_stream_slice)
                                nxt_h = _run_layer_batched(lm2, l2, ov_h, app2, record_routes=False)
                                st_s["overrides"][app2 + 1] = _store_stream(nxt_h)
                                del nxt_h

                    del lm2
                    # Evict override entries no longer referenced by any future app2+1 .. len(sched)!
                    for st_s in active:
                        ov = st_s["overrides"]
                        dead_keys = [jk for jk in ov if last_use.get(int(jk), -1) <= app2]
                        for jk in dead_keys:
                            _release_stream(ov.pop(jk))
                    _free_mem(dev)

                for st_s in looped_streams:
                    ov_h = _OverlayHist(hist_store, st_s["overrides"], _load_stream_slice)
                    hn_end = _final_norm_from_hist(ov_h)
                    for slot in st_s["overrides"].values():
                        _release_stream(slot)
                    st_s["overrides"].clear()
                    final_eval_items.append((st_s["kind"], st_s["key"], hn_end))
                looped_streams.clear()
                _free_mem(dev)

        # Release any cached looped raw layers before loading W_head so head scoring gets full VRAM headroom.
        prefetcher.clear_cache()
        _free_mem(dev, force=True)

        # Load W_head ONCE directly onto dev and reuse across final_eval_items and lm_head scoring (0 redundant PCIe copies!)
        need_head_curve = lm_head_unit is not None and shard_idx == head_shard
        W_head_dev = arch.head_weight().detach().to(dev, dtype) if (final_eval_items or need_head_curve) else None

        # Score ALL propagated final-norm hidden states in ONE fused reference log_softmax pass!
        if final_eval_items and W_head_dev is not None:
            kl_all = _stream_kl_multi_hidden(
                arch, h_final_norm_cpu, [item[2] for item in final_eval_items], W_head_dev, dev, dtype,
            )
            for (kind, key, _hn), kl_rows in zip(final_eval_items, kl_all):
                for d, r_idxs in dom_rows.items():
                    d_kl = sum(kl_rows[r] for r in r_idxs) / float(len(r_idxs))
                    if kind == "map":
                        layer_map_kl_by_domain[d][int(key)] = max(d_kl, 1e-12)
                    elif kind == "submap":
                        l_sb, sb_name = key
                        sublayer_map_kl_by_domain[d][str(sb_name)][int(l_sb)] = max(d_kl, 1e-12)
                    else:
                        direct_unit_kl_by_domain[d][str(key)] = max(d_kl, 0.0)
            final_eval_items.clear()

        # 3. Direct end-to-end lm_head sensitivity in FP32 (H2 + B1):
        #    Single fused pass for W_h6 & W_h8; scales kl_t6 via measured head role ratio 0.262 (codes_fitq10.json)
        #    so W_head kurtosis is preserved consistently with plain8 (no asymmetric MSE-ratio inversion!).
        head_curve_by_domain: dict[str, dict[str, float]] | None = None
        if need_head_curve and W_head_dev is not None:
            head_curve_by_domain = {}
            h_seed = _unit_seed("head", seed)
            head_bytes = int(W_head_dev.numel()) * int(W_head_dev.element_size())
            use_dual = dev.type != "cuda" or _vram_budget_bytes(dev, reserve_gib=3.0) >= 3 * head_bytes
            if use_dual:
                W_h6, _ = _rotated_standin(W_head_dev, bits=6, seed=h_seed, rot_out=False, chunk_rows=8192)
                W_h8, _ = _rotated_standin(W_head_dev, bits=8, seed=h_seed + 101, rot_out=False, chunk_rows=8192)
                kl6_rows, kl8_rows = _stream_kl_dual_head(
                    arch, h_final_norm_cpu, W_head_dev, W_h6, W_h8, dev, dtype,
                )
                del W_h6, W_h8
            else:
                W_h6, _ = _rotated_standin(W_head_dev, bits=6, seed=h_seed, rot_out=False, chunk_rows=8192)
                kl6_rows = _stream_kl_single_head(arch, h_final_norm_cpu, W_head_dev, W_h6, dev, dtype)
                del W_h6
                _free_mem(dev)
                W_h8, _ = _rotated_standin(W_head_dev, bits=8, seed=h_seed + 101, rot_out=False, chunk_rows=8192)
                kl8_rows = _stream_kl_single_head(arch, h_final_norm_cpu, W_head_dev, W_h8, dev, dtype)
                del W_h8

            for d, r_idxs in dom_rows.items():
                kl_h6_raw = sum(kl6_rows[r] for r in r_idxs) / float(len(r_idxs))
                kl_t6 = kl_h6_raw * HEAD_T6_VS_PLAIN6_RATIO
                kl_p8 = sum(kl8_rows[r] for r in r_idxs) / float(len(r_idxs))
                kl_t6 = max(kl_t6, kl_p8)
                head_curve_by_domain[d] = {
                    "t6": round(kl_t6, 10),
                    "8": round(kl_p8, 10),
                }

        del W_head_dev, h_final_norm_cpu
    finally:
        if prefetcher is not None:
            prefetcher.close()
        if hist_store is not None:
            hist_store.close()
        if spill_dir is not None and spill_dir.exists():
            shutil.rmtree(spill_dir, ignore_errors=True)
        if hist_dir is not None and hist_dir.exists():
            shutil.rmtree(hist_dir, ignore_errors=True)
        if own_read_pool is not None:
            own_read_pool.shutdown(wait=True)
            if arch is not None:
                arch.read_pool = None
        del arch
        if dev.type == "cuda" and prev_fp32_state is not None:
            restore_fp32_state(prev_fp32_state)
        _free_mem(dev, force=True)

    if shard_idx == 0 and route_counts:
        _check_cold_expert_coverage(route_counts, n_layers=n_layers, n_experts=n_experts)

    units_meta = [{"uid": u.uid, "layer": int(u.layer), "role": str(u.role)} for u in units]
    out_path.mkdir(parents=True, exist_ok=True)
    has_sub_maps = any(bool(sublayer_map_kl_by_domain[d][sb]) for d in domains for sb in ("attn", "mlp"))
    has_routed_energy = any(bool(routed_energy[sec][d]) for sec in ("gate_up", "down") for d in domains)

    if num_shards > 1:
        shard_doc = {
            "format": SHARD_FORMAT,
            "model": str(model_path),
            "shard": int(shard_idx),
            "num_shards": int(num_shards),
            "rows": int(B),
            "route_rows": int(eff_route_rows),
            "seq_len": int(S),
            "seed": int(seed),
            "n_layers": int(n_layers),
            "domains": domains,
            "layer_regimes": regimes,
            "units_meta": units_meta,
            "unit_iso_sq_by_domain": unit_iso_sq_by_domain,
            "layer_iso_sq_by_domain": {
                d: {str(k): v for k, v in sorted(m.items())} for d, m in layer_iso_sq_by_domain.items()
            },
            "layer_map_kl_by_domain": {
                d: {str(k): v for k, v in sorted(m.items())} for d, m in layer_map_kl_by_domain.items()
            },
            "sublayer_map_kl_by_domain": {
                d: {
                    sb: {str(k): v for k, v in sorted(m.items())}
                    for sb, m in sub_m.items()
                }
                for d, sub_m in sublayer_map_kl_by_domain.items()
            },
            "direct_unit_kl_by_domain": direct_unit_kl_by_domain,
            "head_curve_by_domain": head_curve_by_domain,
            "route_counts": route_counts if route_counts else None,
            "expert_errors": expert_errors if expert_errors else None,
            "routed_energy": routed_energy if has_routed_energy else None,
        }
        shard_file = out_path / f"shard_{shard_idx}_of_{num_shards}.json"
        atomic_write_json(shard_file, shard_doc, indent=2, sort_keys=True, trailing_newline=True)
        return {"path": str(shard_file), "document": shard_doc}

    doc = _assemble_sensitivity_doc(
        model_path=str(model_path),
        rows=B,
        seq_len=S,
        seed=seed,
        n_layers=n_layers,
        domains=domains,
        units_meta=units_meta,
        unit_iso_sq_by_domain=unit_iso_sq_by_domain,
        layer_iso_sq_by_domain=layer_iso_sq_by_domain,
        layer_map_kl_by_domain=layer_map_kl_by_domain,
        direct_unit_kl_by_domain=direct_unit_kl_by_domain,
        layer_regimes=regimes,
        head_curve_by_domain=head_curve_by_domain,
        route_counts=route_counts if route_counts else None,
        expert_errors=expert_errors if expert_errors else None,
        sublayer_map_kl_by_domain=sublayer_map_kl_by_domain if has_sub_maps else None,
        route_rows=eff_route_rows,
        routed_energy=routed_energy if has_routed_energy else None,
    )
    sens_file = out_path / "sensitivity.json"
    atomic_write_json(sens_file, doc, indent=2, sort_keys=True, trailing_newline=True)
    return {"path": str(sens_file), "document": doc}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m fitq.budget.auto_sensitivity",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model", default=None, help="HuggingFace model directory (config.json + safetensors)")
    p.add_argument("--text", default=None, help="Packed calibration text directory (tokens.pt / manifest.json)")
    p.add_argument("--out", required=True, help="Output directory for sensitivity.json (or shard file)")
    p.add_argument("--device", default="cuda", help="Execution device (default: cuda)")
    p.add_argument("--model-settings", default=None, metavar="FILE", help="Optional explicit model settings JSON path")
    p.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS, help=f"Stratified calibration rows to sweep (default: {DEFAULT_MAX_ROWS})")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help=f"Tokens per row to sweep (default: {DEFAULT_MAX_TOKENS})")
    p.add_argument(
        "--route-rows",
        default="auto",
        metavar="auto|N",
        help="Clean MoE routing rows: 'auto' (adaptive streaming convergence with tail<10<=5%% & Spearman>=0.99 while KL stays at --max-rows) or positive integer (default: auto)",
    )
    p.add_argument("--seed", type=int, default=0, help="Deterministic rotation seed (default: 0)")
    p.add_argument("--shard", default=None, metavar="I/N", help="Optional 0-based GPU shard I/N (e.g. 0/2, 1/2)")
    p.add_argument("--clean-cache", default=None, metavar="DIR", help="Optional shared directory to cache/reuse clean-pass activations across shards")
    p.add_argument("--clean-only", action="store_true", help="Populate --clean-cache and exit (used before parallel multi-GPU shards)")
    p.add_argument("--merge", nargs="+", default=None, metavar="SHARD", help="Merge shard files/dirs from --shard I/N into --out/sensitivity.json")
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"],
                   help="Within-layer MoE expert CPU offload: auto (default) | always | never")
    p.add_argument("--offload-expert-chunk", type=int, default=None, metavar="N",
                   help="Experts per GPU transfer chunk when --offload-experts is active (default: auto <= 4 GiB/chunk)")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        if a.offload_expert_chunk is not None and int(a.offload_expert_chunk) < 1:
            raise AutoSensitivityError(f"--offload-expert-chunk must be >= 1, got {a.offload_expert_chunk}")
        if a.merge:
            res = merge_shards(a.merge, a.out)
            n_u = len(res["document"]["units"])
            print(f"[fitq auto_sensitivity] merged {len(a.merge)} shards ({n_u} units) -> {res['path']}", flush=True)
            return 0
        if not a.model or not a.text:
            raise AutoSensitivityError("--model and --text are required unless --merge is given")
        res = run_auto_sensitivity(
            a.model,
            a.text,
            a.out,
            device=a.device,
            model_settings=a.model_settings,
            max_rows=a.max_rows,
            max_tokens=a.max_tokens,
            route_rows=a.route_rows,
            seed=a.seed,
            shard=a.shard,
            clean_cache_dir=a.clean_cache,
            clean_only=bool(a.clean_only),
            offload_experts=a.offload_experts,
            offload_expert_chunk=a.offload_expert_chunk,
        )
    except (AutoSensitivityError, automap.AutoMapError, ValueError, FileNotFoundError) as e:
        print(f"fitq auto_sensitivity: {e}", file=sys.stderr)
        return 2
    if a.clean_only:
        print(f"[fitq auto_sensitivity] clean cache populated -> {res['path']}", flush=True)
    elif a.shard:
        print(f"[fitq auto_sensitivity] shard {a.shard} -> {res['path']}", flush=True)
    else:
        n_u = len(res["document"]["units"])
        print(f"[fitq auto_sensitivity] measured {n_u} units -> {res['path']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
