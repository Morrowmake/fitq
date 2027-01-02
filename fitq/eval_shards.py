# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Multi-GPU row-sharded orchestration and bit-exact shard merging for ``fitq eval``.

Partitions each evaluation pass along batch-size-aligned contiguous row boundaries so every
worker executes identical GEMM batch shapes and sequence lengths to a single-GPU run, saves
only masked active-token metric vectors per shard (compact ``.npz``), and reconstructs the
exact global 2D metric arrays for bit-exact quantiles, domain/sub-domain/position breakdowns,
and per-row summaries.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

import numpy as np
import torch

from fitq.convert.runtime.compat import disable_matmul_tf32
from fitq.convert.runtime.subprocess_orch import (
    parse_gpus as _orch_parse_gpus,
    spawn_stage,
    terminate_procs,
)
from fitq.eval_text import EvalError

EVAL_SHARD_FORMAT = "fitq-eval-shard/1"
EVAL_SHARD_PLAN_FORMAT = "fitq-eval-shard-plan/1"
OOM_PASS2_WARNING = (
    "Skipped 16K long-context pass due to CUDA OOM; returning 4K results only "
    "(pass --no-long to skip explicitly)."
)

SCORED_ARRAY_SPECS: tuple[tuple[str, Any], ...] = (
    ("kl", np.float64),
    ("rev_kl", np.float64),
    ("top1", np.bool_),
    ("top5", np.bool_),
    ("hc_mask", np.bool_),
    ("hc_flip", np.bool_),
    ("nll_o", np.float64),
    ("nll_q", np.float64),
    ("top1_prob", np.float32),
)

_FLOAT_ARRAY_KEYS = frozenset({"kl", "rev_kl", "nll_o", "nll_q", "top1_prob"})


def extract_flip_records(
    orig_logits: torch.Tensor,
    quant_logits: torch.Tensor,
    kl_tok: torch.Tensor,
    hc_flip_tok: torch.Tensor,
    active_flat_idx: torch.Tensor,
    *,
    r0: int,
    b_pred: int,
) -> list[dict[str, Any]]:
    """Extract per-flip diagnostic records for tokens where ``hc_flip_tok`` is True (zero overhead when none)."""
    f_loc = torch.nonzero(hc_flip_tok, as_tuple=False).squeeze(-1)
    if f_loc.numel() == 0:
        return []
    import torch.nn.functional as F

    lp = F.log_softmax(orig_logits.index_select(0, f_loc).float(), dim=-1)
    lq = F.log_softmax(quant_logits.index_select(0, f_loc).float(), dim=-1)
    k2 = min(2, int(lp.shape[-1]))
    t_top = lp.topk(k2, dim=-1)
    t1_ids = t_top.indices[:, 0]
    t_p1 = t_top.values[:, 0].exp()
    t_margin = (t_top.values[:, 0] - t_top.values[:, 1]) if k2 >= 2 else torch.zeros_like(t_p1)
    q_top1_val, q1_ids = lq.max(dim=-1)
    q_for_t1 = lq.gather(-1, t1_ids.unsqueeze(-1)).squeeze(-1)
    q_margin = q_for_t1 - q_top1_val
    kl_sel = kl_tok.index_select(0, f_loc)

    flat_pos = active_flat_idx.index_select(0, f_loc.to(device=active_flat_idx.device)).detach().cpu().tolist()
    p1_list = t_p1.detach().cpu().tolist()
    tm_list = t_margin.detach().cpu().tolist()
    qm_list = q_margin.detach().cpu().tolist()
    kl_list = kl_sel.detach().cpu().tolist()
    t1_list = t1_ids.detach().cpu().tolist()
    q1_list = q1_ids.detach().cpu().tolist()
    out: list[dict[str, Any]] = []
    for fp, tp1, tm, qm, kl_v, tid, qid in zip(flat_pos, p1_list, tm_list, qm_list, kl_list, t1_list, q1_list):
        fp_i = int(fp)
        out.append({
            "row": int(r0) + fp_i // int(b_pred),
            "pos": fp_i % int(b_pred),
            "teacher_p1": float(tp1),
            "teacher_margin": float(tm),
            "quant_margin": float(qm),
            "kl": float(kl_v),
            "top1_id": int(tid),
            "quant_top1_id": int(qid),
        })
    return out


def write_flips_jsonl(
    out_path: str | Path,
    r1_flips: list[dict[str, Any]] | None,
    r2_flips: list[dict[str, Any]] | None,
    *,
    n1: int,
    text_info: dict[str, Any],
) -> int:
    """Write deterministic per-flip JSONL diagnostics ordered by ``(doc_id, pos)``."""
    row_cats = text_info.get("row_categories")
    row_sds = text_info.get("row_sub_domains")
    combined: list[dict[str, Any]] = []
    for rec in (r1_flips or ()):
        doc_id = int(rec["row"])
        combined.append((doc_id, int(rec["pos"]), rec))
    for rec in (r2_flips or ()):
        doc_id = int(n1) + int(rec["row"])
        combined.append((doc_id, int(rec["pos"]), rec))
    combined.sort(key=lambda item: (item[0], item[1]))

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for doc_id, pos, rec in combined:
        dom = str(row_cats[doc_id]) if (isinstance(row_cats, list) and doc_id < len(row_cats) and row_cats[doc_id] is not None) else None
        sd = str(row_sds[doc_id]) if (isinstance(row_sds, list) and doc_id < len(row_sds) and row_sds[doc_id] is not None) else None
        payload = {
            "doc_id": doc_id,
            "domain": dom,
            "sub_domain": sd,
            "pos": pos,
            "teacher_p1": float(rec["teacher_p1"]),
            "teacher_margin": float(rec["teacher_margin"]),
            "quant_margin": float(rec["quant_margin"]),
            "kl": float(rec["kl"]),
            "top1_id": int(rec["top1_id"]),
            "quant_top1_id": int(rec["quant_top1_id"]),
        }
        lines.append(json.dumps(payload, separators=(",", ":")))
    from fitq.convert.runtime.atomic import atomic_write_text

    atomic_write_text(dst, ("\n".join(lines) + "\n") if lines else "")
    return len(lines)


def arch_has_history(arch) -> bool:
    """Return True iff ``arch`` carries attention-residual or cross-layer history."""
    if arch is None:
        return False
    return bool(getattr(arch, "has_history", False)) or hasattr(arch, "final_blocks")


def resolve_single_gpu_device(gpu_id: str) -> str:
    """Map a parsed GPU identifier to its in-process PyTorch logical ``cuda:<idx>`` device."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        visible = list(dict.fromkeys(t.strip() for t in cvd.split(",") if t.strip()))
        if gpu_id in visible:
            return f"cuda:{visible.index(gpu_id)}"
    if str(gpu_id).isdigit():
        return f"cuda:{int(gpu_id)}"
    return "cuda:0"


def parse_eval_gpus(gpus: str | None, *, device: str = "auto") -> list[str]:
    """Validate and parse ``--gpus`` for ``fitq eval`` with strict device-conflict refusal."""
    if gpus is None:
        return []
    spec = str(gpus).strip()
    if not spec:
        raise EvalError(
            "--gpus cannot be empty; pass 'auto' or comma-separated non-negative GPU IDs (e.g. 0,1)"
        )

    dev_norm = str(device).strip().lower()
    if dev_norm == "cpu" or (dev_norm not in ("auto", "cuda") and not dev_norm.startswith("cuda:")):
        raise EvalError(
            f"Cannot combine --gpus {gpus!r} with --device {device!r}; omit --gpus to run on {device!r}."
        )

    gpu_ids = _orch_parse_gpus(spec, error_cls=EvalError)
    if not gpu_ids:
        raise EvalError(
            f"--gpus {gpus!r}: expected 'auto' or comma-separated non-negative GPU IDs (e.g. 0,1)"
        )

    if dev_norm.startswith("cuda:"):
        idx_part = dev_norm.split(":", 1)[1].strip()
        if not idx_part.isdigit():
            raise EvalError(f"Invalid --device {device!r}")
        if len(gpu_ids) > 1:
            raise EvalError(
                f"Cannot combine multi-GPU --gpus {gpus!r} with explicit single device --device {device!r}; "
                "use --device auto or --device cuda."
            )
        mapped_dev = resolve_single_gpu_device(gpu_ids[0])
        if mapped_dev != f"cuda:{int(idx_part)}":
            raise EvalError(
                f"Conflicting --gpus {gpus!r} (resolves to {mapped_dev}) and --device {device!r}."
            )
    return gpu_ids


def parse_shard_spec(spec: str) -> tuple[int, int]:
    """Parse ``K/M`` shard specification into ``(shard_idx, num_shards)`` with ``0 <= K < M``."""
    raw = str(spec).strip()
    if "/" not in raw:
        raise EvalError(f"Invalid --_shard {spec!r}: expected 'K/M' (e.g. '0/2')")
    left, right = raw.split("/", 1)
    if not left.strip().isdigit() or not right.strip().isdigit():
        raise EvalError(f"Invalid --_shard {spec!r}: K and M must be non-negative integers")
    k, m = int(left.strip()), int(right.strip())
    if m < 1 or k < 0 or k >= m:
        raise EvalError(f"Invalid --_shard {spec!r}: expected 0 <= K < M with M >= 1")
    return k, m


def parse_stagger_seconds() -> float:
    """Read optional ``FITQ_SHARD_STAGGER_S`` worker spawn delay (default ``0.0``)."""
    raw = os.environ.get("FITQ_SHARD_STAGGER_S", "").strip()
    if not raw:
        return 0.0
    try:
        val = float(raw)
    except ValueError:
        raise EvalError(f"Invalid FITQ_SHARD_STAGGER_S={raw!r}: expected non-negative float seconds") from None
    if not math.isfinite(val) or val < 0.0:
        raise EvalError(f"Invalid FITQ_SHARD_STAGGER_S={raw!r}: expected finite value >= 0")
    return val


def compute_batch_aligned_ranges(
    total_rows: int,
    n_shards: int,
    batch_size: int,
    *,
    row_lens: list[int] | None = None,
) -> list[tuple[int, int]]:
    """Partition ``[0, total_rows)`` into ``n_shards`` disjoint contiguous batch-aligned slices.

    Every non-final slice boundary is an exact multiple of ``batch_size``, preserving identical
    GEMM batch boundaries and per-batch sequence trimming to a single-GPU run without reordering
    rows. When ``row_lens`` is supplied with varying batch lengths, minimizes the maximum per-shard
    batch compute cost via contiguous painter's partition DP. Shards beyond available batches
    receive empty ranges ``(total_rows, total_rows)``.
    """
    n = int(total_rows)
    m = int(n_shards)
    bs = max(1, int(batch_size))
    if n < 0 or m < 1:
        raise EvalError(f"Invalid shard partition parameters: total_rows={n}, n_shards={m}")
    if n == 0:
        return [(0, 0)] * m
    n_batches = (n + bs - 1) // bs
    active = min(m, n_batches)
    use_weighted = False
    batch_costs: list[float] = []
    if row_lens is not None and len(row_lens) >= n and active > 1 and n_batches > active:
        for bi in range(n_batches):
            r0 = bi * bs
            r1 = min(n, r0 + bs)
            max_l = max(1, max(int(row_lens[r]) for r in range(r0, r1)))
            batch_costs.append(float(r1 - r0) * float(max_l) * (1.0 + float(max_l) / 8192.0))
        if max(batch_costs) > min(batch_costs) * 1.0001:
            use_weighted = True

    ranges: list[tuple[int, int]] = []
    if use_weighted:
        prefix = [0.0]
        for c in batch_costs:
            prefix.append(prefix[-1] + c)
        inf = float("inf")
        dp = [[inf] * (n_batches + 1) for _ in range(active + 1)]
        split = [[0] * (n_batches + 1) for _ in range(active + 1)]
        dp[0][0] = 0.0
        for k in range(1, active + 1):
            for j in range(k, n_batches - (active - k) + 1):
                best_v = inf
                best_i = k - 1
                for i in range(k - 1, j):
                    cand = max(dp[k - 1][i], prefix[j] - prefix[i])
                    if cand < best_v:
                        best_v = cand
                        best_i = i
                dp[k][j] = best_v
                split[k][j] = best_i
        bounds = [n_batches]
        cur = n_batches
        for k in range(active, 0, -1):
            cur = split[k][cur]
            bounds.append(cur)
        bounds.reverse()
        for k in range(active):
            b0, b1 = bounds[k], bounds[k + 1]
            ranges.append((min(n, b0 * bs), min(n, b1 * bs)))
    else:
        for k in range(active):
            b0 = k * n_batches // active
            b1 = (k + 1) * n_batches // active
            ranges.append((min(n, b0 * bs), min(n, b1 * bs)))
    for _ in range(active, m):
        ranges.append((n, n))
    return ranges


_PER_BATCH_LAUNCH_OVERHEAD_TOKS = 2048.0


def slice_compute_cost(
    r0: int,
    r1: int,
    batch_size: int,
    row_lens: list[int] | None = None,
    seq_len: int = 0,
) -> float:
    """Estimate compute cost of contiguous slice ``[r0, r1)`` including fixed per-batch dispatch overhead."""
    a, b = int(r0), int(r1)
    if b <= a:
        return 0.0
    bs = max(1, int(batch_size))
    cost = 0.0
    has_rl = row_lens is not None and len(row_lens) >= b
    for bi in range(a, b, bs):
        be = min(b, bi + bs)
        if has_rl:
            max_l = max(1, max(int(row_lens[r]) for r in range(bi, be)))  # type: ignore[index]
        else:
            max_l = max(1, int(seq_len))
        cost += _PER_BATCH_LAUNCH_OVERHEAD_TOKS + float(be - bi) * float(max_l) * (1.0 + float(max_l) / 8192.0)
    return cost


def balance_cross_pass_ranges(
    pass_ranges: list[list[tuple[int, int]]],
    pass_costs: list[list[float]],
) -> list[list[tuple[int, int]]]:
    """Permute per-pass contiguous shard slices across GPUs to minimize total multi-pass makespan.

    Every slice ``(r0, r1)`` within each pass is kept bit-for-bit identical (preserving batch
    boundaries, GEMM shapes, and ``ref-cache`` keys), while LPT assignment + 2-opt pairwise swap
    polish prevents heavy slices from multiple passes from stacking onto the same GPU.
    """
    n_passes = len(pass_ranges)
    if n_passes <= 1:
        return [list(r) for r in pass_ranges]
    if len(pass_costs) != n_passes:
        raise EvalError(f"balance_cross_pass_ranges: pass count mismatch ({n_passes} != {len(pass_costs)})")
    m = len(pass_ranges[0])
    if m <= 1:
        return [list(r) for r in pass_ranges]
    for p_idx in range(n_passes):
        if len(pass_ranges[p_idx]) != m or len(pass_costs[p_idx]) != m:
            raise EvalError(f"balance_cross_pass_ranges: pass {p_idx} shard count mismatch (expected {m})")

    orig_loads = [sum(float(pass_costs[p][g]) for p in range(n_passes)) for g in range(m)]
    orig_max = max(orig_loads)

    # Order passes by descending cost spread so high-variance passes (e.g. long_16k) anchor placement first.
    pass_order = sorted(
        range(n_passes),
        key=lambda p: (-(max(pass_costs[p]) - min(pass_costs[p])), -max(pass_costs[p]), p),
    )
    assign_idx: list[list[int]] = [list(range(m)) for _ in range(n_passes)]
    loads = [0.0] * m
    for p in pass_order:
        slices_desc = sorted(range(m), key=lambda s: (-float(pass_costs[p][s]), s))
        gpus_asc = sorted(range(m), key=lambda g: (loads[g], g))
        perm = [0] * m
        for g, s in zip(gpus_asc, slices_desc):
            perm[g] = s
            loads[g] += float(pass_costs[p][s])
        assign_idx[p] = perm

    # Deterministic 2-opt swap polish to further tighten makespan / spread across GPUs.
    for _ in range(16):
        improved = False
        for p in pass_order:
            perm = assign_idx[p]
            costs_p = pass_costs[p]
            for g1 in range(m):
                c1 = float(costs_p[perm[g1]])
                for g2 in range(g1 + 1, m):
                    c2 = float(costs_p[perm[g2]])
                    if c1 == c2:
                        continue
                    old_pair_max = max(loads[g1], loads[g2])
                    new_l1 = loads[g1] - c1 + c2
                    new_l2 = loads[g2] - c2 + c1
                    new_pair_max = max(new_l1, new_l2)
                    if new_pair_max + 1e-9 < old_pair_max or (
                        abs(new_pair_max - old_pair_max) <= 1e-9
                        and abs(new_l1 - new_l2) + 1e-9 < abs(loads[g1] - loads[g2])
                    ):
                        perm[g1], perm[g2] = perm[g2], perm[g1]
                        loads[g1], loads[g2] = new_l1, new_l2
                        improved = True
                        c1 = c2
        if not improved:
            break

    # Zero-regression guarantee: keep exact original assignment unless makespan strictly improves.
    if max(loads) >= orig_max - 1e-9:
        return [list(r) for r in pass_ranges]

    return [[pass_ranges[p][assign_idx[p][g]] for g in range(m)] for p in range(n_passes)]


def row_slice_sha256(ids: torch.Tensor, row_lens: list[int], r0: int, r1: int) -> str:
    """Deterministic SHA-256 over trimmed unpadded token rows ``[r0, r1)``."""
    h = hashlib.sha256()
    arr = ids.detach().cpu().numpy()
    for r_i in range(int(r0), int(r1)):
        ln = int(row_lens[r_i])
        h.update(ln.to_bytes(8, "little"))
        h.update(arr[r_i, :ln].astype(np.int64, copy=False).tobytes())
    return h.hexdigest()


def _verify_shard_tokens(plan: dict[str, Any], ids: torch.Tensor | None, k: int, pass_key: str) -> str:
    """Bind the worker receipt to the assigned, unpadded rows actually loaded."""
    label = f"Eval shard {k} {pass_key}"
    expected = plan.get("row_token_sha256s") if isinstance(plan, dict) else None
    if not isinstance(expected, (list, tuple)) or k >= len(expected) or not isinstance(expected[k], str):
        raise EvalError(f"{label} missing or invalid row_token_sha256 in shard plan")
    if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64):
        raise EvalError(f"{label} missing or invalid token IDs in shard plan")
    try:
        r0, r1 = map(int, plan["ranges"][k])
        lengths = plan["row_lengths"]
        if not 0 <= r0 <= r1 <= min(len(lengths), ids.shape[0]):
            raise ValueError("row range outside loaded token rows")
        if any(not 0 <= int(n) <= ids.shape[1] for n in lengths[r0:r1]):
            raise ValueError("row length outside loaded token width")
        actual = row_slice_sha256(ids, lengths, r0, r1)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        raise EvalError(f"{label} invalid token rows in shard plan: {exc}") from None
    if actual != expected[k]:
        raise EvalError(f"{label} row_token_sha256 mismatch for rows [{r0}, {r1}); regenerate the shard plan")
    return actual


def compute_plan_signature(
    *,
    orig_model: str | Path,
    quant_model: str | Path,
    activation: str,
    sim_tp: int = 1,
    dtype: str,
    score_tokens_mode: str,
    kl_mask_mode: str = "auto",
    dual_pass: bool,
    pass1_meta: dict[str, Any],
    pass2_meta: dict[str, Any] | None,
) -> str:
    """Deterministic SHA-256 signature tying all shards to identical inputs and pass settings."""
    payload = {
        "format": EVAL_SHARD_PLAN_FORMAT,
        "orig_model": str(Path(orig_model).resolve()),
        "quant_model": str(Path(quant_model).resolve()),
        "activation": str(activation),
        **({"sim_tp": int(sim_tp)} if int(sim_tp) != 1 else {}),
        "dtype": str(dtype),
        "score_tokens_mode": str(score_tokens_mode),
        "kl_mask_mode": str(kl_mask_mode),
        "dual_pass": bool(dual_pass),
        "pass1": {
            "trimmed_ids_sha256": str(pass1_meta["trimmed_ids_sha256"]),
            "total_rows": int(pass1_meta["total_rows"]),
            "seq_len": int(pass1_meta["seq_len"]),
            "eff_bs": int(pass1_meta["eff_bs"]),
        },
        "pass2": (
            {
                "trimmed_ids_sha256": str(pass2_meta["trimmed_ids_sha256"]),
                "total_rows": int(pass2_meta["total_rows"]),
                "seq_len": int(pass2_meta["seq_len"]),
                "eff_bs": int(pass2_meta["eff_bs"]),
            }
            if pass2_meta is not None
            else None
        ),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _slice_optional_list(vals: list | None, r0: int, r1: int) -> list | None:
    if not isinstance(vals, list):
        return None
    return list(vals[r0:r1])


def pack_pass_result(
    prefix: str,
    pass_res: dict[str, Any] | None,
    *,
    pass_name: str | None,
    status: str,
    total_rows: int,
    seq_len: int,
    eff_bs: int,
    trimmed_ids_sha256: str,
    r0: int,
    r1: int,
    row_token_sha256: str,
    row_lengths: list[int],
    row_categories: list[str] | None,
    row_sub_domains: list[str | None] | None,
    row_sub_langs: list[str | None] | None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Serialize only masked active-token vectors for a single pass of one shard."""
    orig_rows = list(range(int(r0), int(r1)))
    meta: dict[str, Any] = {
        "pass_name": pass_name,
        "status": str(status),
        "total_rows": int(total_rows),
        "seq_len": int(seq_len),
        "eff_bs": int(eff_bs),
        "trimmed_ids_sha256": str(trimmed_ids_sha256),
        "row_range": [int(r0), int(r1)],
        "orig_row_indices": orig_rows,
        "row_token_sha256": str(row_token_sha256),
        "row_lengths": [int(x) for x in row_lengths],
        "row_categories": row_categories,
        "row_sub_domains": row_sub_domains,
        "row_sub_langs": row_sub_langs,
        "scored_tokens": 0,
    }
    arrays: dict[str, np.ndarray] = {}
    if status != "ok" or pass_res is None:
        return meta, arrays

    mask_2d = np.asarray(pass_res["score_mask_np"], dtype=np.bool_)
    loc_r, loc_p = np.nonzero(mask_2d)
    glob_r = (loc_r + int(r0)).astype(np.int32)
    pos_i = loc_p.astype(np.int32)
    meta["scored_tokens"] = int(glob_r.size)
    arrays[f"{prefix}_row_idx"] = glob_r
    arrays[f"{prefix}_pos_idx"] = pos_i
    scored = pass_res["scored"]
    for key, dt in SCORED_ARRAY_SPECS:
        arrays[f"{prefix}_{key}"] = np.asarray(scored[key][loc_r, loc_p], dtype=dt)
    if pass_res.get("flips") is not None:
        meta["flips"] = [{**rec, "row": int(rec["row"]) + int(r0)} for rec in pass_res["flips"]]
    return meta, arrays


def original_weight_files(orig_dir: Path) -> dict[str, list[int | str]]:
    """Compare active shards across hosts without hashing tensor payloads or local paths."""
    from fitq.convert.ckpt import active_weight_files, read_header_bytes

    try:
        files = {}
        for name in active_weight_files(orig_dir):
            path = orig_dir / name
            files[name] = [path.stat().st_size, hashlib.sha256(read_header_bytes(path)).hexdigest()]
        return files
    except (OSError, ValueError, KeyError) as exc:
        raise EvalError(f"Multi-host eval could not identify original weight files in {orig_dir}: {exc}") from exc


def model_identity_digests(orig_dir: Path, quant_path: Path) -> tuple[str, str]:
    """Compute host-independent SHA-256 digests for ``orig_dir`` config (``config.json`` or ``params.json``) and ``quant_path``.

    Fails closed with :class:`EvalError` if either digest cannot be resolved so peer verification can never match ``None == None``.
    """
    cfg_sha: str | None = None
    orig_p = Path(orig_dir)
    for cfg_name in ("config.json", "params.json"):
        cfg_p = orig_p / cfg_name
        if cfg_p.is_file():
            try:
                cfg_sha = hashlib.sha256(cfg_p.read_bytes()).hexdigest()
                break
            except OSError:
                cfg_sha = None
    if cfg_sha is None:
        raise EvalError(
            f"Multi-host eval could not resolve original model config digest in {orig_p} "
            "(expected readable config.json or params.json)"
        )
    quant_sha: str | None = None
    qp = Path(quant_path)
    try:
        raw_q = json.loads(qp.read_text(encoding="utf-8"))
        qmeta = raw_q.get("meta") if isinstance(raw_q, dict) else None
        if isinstance(qmeta, dict):
            qval = qmeta.get("weights_sha256") or qmeta.get("signature")
            if isinstance(qval, str) and qval:
                quant_sha = qval
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        quant_sha = None
    if quant_sha is None and qp.is_file():
        try:
            quant_sha = hashlib.sha256(qp.read_bytes()).hexdigest()
        except OSError:
            quant_sha = None
    if quant_sha is None:
        raise EvalError(f"Multi-host eval could not resolve quantized weights digest for {qp}")
    return cfg_sha, quant_sha


def save_shard_payload(path: Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    """Atomically save a shard payload ``.npz`` (metadata JSON + active-token arrays)."""
    import platform

    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    host_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", str(platform.node() or "host")).strip("_") or "host"
    tmp = dst.with_name(f"{dst.name}.{host_tag}.{os.getpid()}.tmp")
    meta_bytes = np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)
    try:
        with open(tmp, "wb") as fh:
            np.savez(fh, meta_json=meta_bytes, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_shard_payload(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load and structurally validate a shard payload ``.npz`` (never uses pickle)."""
    p = Path(path)
    if not p.is_file():
        raise EvalError(f"Missing eval shard file: {p}")
    try:
        with np.load(p, allow_pickle=False) as zf:
            if "meta_json" not in zf.files:
                raise EvalError(f"Corrupted eval shard {p}: missing 'meta_json'")
            raw_meta = bytes(np.asarray(zf["meta_json"], dtype=np.uint8).tobytes()).decode("utf-8")
            meta = json.loads(raw_meta)
            arrays = {k: np.array(zf[k], copy=True) for k in zf.files if k != "meta_json"}
    except EvalError:
        raise
    except Exception as e:
        raise EvalError(f"Failed to read eval shard {p}: {e}") from None

    if not isinstance(meta, dict) or meta.get("format") != EVAL_SHARD_FORMAT:
        raise EvalError(
            f"Invalid eval shard format in {p}: expected {EVAL_SHARD_FORMAT!r}, got {meta.get('format') if isinstance(meta, dict) else type(meta).__name__!r}"
        )
    return meta, arrays


def _reconstruct_pass_from_shards(
    shards: list[tuple[dict[str, Any], dict[str, np.ndarray]]],
    *,
    pass_key: str,
    prefix: str,
    expected_pass: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Validate and merge one pass across all shards into exact global 2D metric arrays.

    Returns ``(pass_result_dict | None, hit_oom)``.
    """
    p_metas = []
    for meta, _arrs in shards:
        passes = meta.get("passes")
        if not isinstance(passes, dict) or pass_key not in passes or not isinstance(passes[pass_key], dict):
            raise EvalError(f"Eval shard {meta.get('shard_idx')} missing metadata for {pass_key!r}")
        p_metas.append(passes[pass_key])

    ref = p_metas[0]
    total_rows = int(ref["total_rows"])
    seq_len = int(ref["seq_len"])
    eff_bs = int(ref["eff_bs"])
    trimmed_sha = str(ref["trimmed_ids_sha256"])
    pred_len = seq_len - 1
    if total_rows < 1 or seq_len < 2 or eff_bs < 1:
        raise EvalError(f"Invalid {pass_key} dimensions in shard 0: rows={total_rows}, seq_len={seq_len}, eff_bs={eff_bs}")

    if expected_pass is not None:
        if trimmed_sha != str(expected_pass["trimmed_ids_sha256"]):
            raise EvalError(
                f"Eval shard {pass_key} trimmed_ids_sha256 mismatch: got {trimmed_sha[:16]}... "
                f"!= expected {str(expected_pass['trimmed_ids_sha256'])[:16]}..."
            )
        if total_rows != int(expected_pass["total_rows"]) or seq_len != int(expected_pass["seq_len"]):
            raise EvalError(
                f"Eval shard {pass_key} shape mismatch: got ({total_rows}, {seq_len}) "
                f"!= expected ({expected_pass['total_rows']}, {expected_pass['seq_len']})"
            )
        if eff_bs != int(expected_pass["eff_bs"]):
            raise EvalError(
                f"Eval shard {pass_key} batch_size mismatch: got {eff_bs} != expected {expected_pass['eff_bs']}"
            )

    for s_idx, pm in enumerate(p_metas):
        if str(pm.get("trimmed_ids_sha256")) != trimmed_sha:
            raise EvalError(f"Eval shard {s_idx} {pass_key} trimmed_ids_sha256 mismatch across shards")
        if int(pm.get("total_rows", -1)) != total_rows or int(pm.get("seq_len", -1)) != seq_len:
            raise EvalError(f"Eval shard {s_idx} {pass_key} total_rows/seq_len mismatch across shards")
        if int(pm.get("eff_bs", -1)) != eff_bs:
            raise EvalError(f"Eval shard {s_idx} {pass_key} eff_bs mismatch across shards")
        status = str(pm.get("status", ""))
        if status not in ("ok", "empty", "oom"):
            raise EvalError(f"Eval shard {s_idx} {pass_key} has invalid status {status!r}")
        if status == "oom" and pass_key == "pass1":
            raise EvalError(f"Eval shard {s_idx} hit OOM on primary pass ({pass_key})")

    if any(str(pm.get("status")) == "oom" for pm in p_metas):
        return None, True

    # Verify exact disjoint complete row coverage 0..total_rows-1
    covered_rows: set[int] = set()
    row_lens_full: list[int] = [0] * total_rows
    expected_row_shas = (
        expected_pass.get("row_token_sha256s") if isinstance(expected_pass, dict) else None
    )
    expected_lengths = expected_pass.get("row_lengths") if expected_pass is not None else None
    if expected_lengths is not None and (
        not isinstance(expected_lengths, (list, tuple)) or len(expected_lengths) != total_rows
    ):
        raise EvalError(f"Eval shard {pass_key} invalid row_lengths in plan")
    for s_idx, pm in enumerate(p_metas):
        orig_rows = [int(r) for r in (pm.get("orig_row_indices") or ())]
        r_lens = pm.get("row_lengths", ())
        if not isinstance(r_lens, (list, tuple)) or len(r_lens) != len(orig_rows):
            raise EvalError(f"Eval shard {s_idx} {pass_key} row_lengths count mismatch")
        if expected_row_shas is not None and s_idx < len(expected_row_shas):
            if str(pm.get("row_token_sha256")) != str(expected_row_shas[s_idx]):
                raise EvalError(
                    f"Eval shard {s_idx} {pass_key} row_token_sha256 mismatch "
                    "(shard evaluated different token rows than expected)"
                )
        for r_g, r_l in zip(orig_rows, r_lens):
            if r_g < 0 or r_g >= total_rows:
                raise EvalError(f"Eval shard {s_idx} {pass_key} row index {r_g} out of range 0..{total_rows - 1}")
            if r_g in covered_rows:
                raise EvalError(f"Duplicate row index {r_g} across eval shards in {pass_key}")
            if type(r_l) is not int or not 1 <= r_l <= seq_len:
                raise EvalError(f"Eval shard {s_idx} {pass_key} invalid row_lengths value {r_l!r} for row {r_g}")
            if expected_lengths is not None and r_l != expected_lengths[r_g]:
                raise EvalError(f"Eval shard {s_idx} {pass_key} row_lengths mismatch vs plan for row {r_g}")
            covered_rows.add(r_g)
            row_lens_full[r_g] = r_l
        if str(pm["status"]) == "empty" and orig_rows:
            raise EvalError(f"Eval shard {s_idx} {pass_key} marked 'empty' despite owning {len(orig_rows)} rows")
        if str(pm["status"]) == "ok" and not orig_rows:
            raise EvalError(f"Eval shard {s_idx} {pass_key} marked 'ok' with 0 owned rows")

    if covered_rows != set(range(total_rows)):
        missing = sorted(set(range(total_rows)) - covered_rows)[:5]
        raise EvalError(
            f"Incomplete row coverage across eval shards in {pass_key}: "
            f"covered {len(covered_rows)}/{total_rows} rows (missing e.g. {missing})"
        )

    # Position p predicts token p+1, which must be inside the unpadded row.
    pred_lens = np.asarray(row_lens_full, dtype=np.int64) - 1
    score_mask_np = np.zeros((total_rows, pred_len), dtype=np.bool_)
    scored: dict[str, np.ndarray] = {
        key: np.zeros((total_rows, pred_len), dtype=dt) for key, dt in SCORED_ARRAY_SPECS
    }

    for s_idx, ((meta, arrs), pm) in enumerate(zip(shards, p_metas)):
        if str(pm["status"]) != "ok":
            continue
        owned_set = set(int(r) for r in pm["orig_row_indices"])
        n_tok = int(pm.get("scored_tokens", -1))
        if n_tok < 0:
            raise EvalError(f"Eval shard {s_idx} {pass_key} has invalid scored_tokens={n_tok}")

        rk_key, pk_key = f"{prefix}_row_idx", f"{prefix}_pos_idx"
        if rk_key not in arrs or pk_key not in arrs:
            raise EvalError(f"Eval shard {s_idx} {pass_key} missing coordinate arrays ({rk_key}/{pk_key})")
        r_vec = np.asarray(arrs[rk_key], dtype=np.int64).reshape(-1)
        p_vec = np.asarray(arrs[pk_key], dtype=np.int64).reshape(-1)
        if r_vec.size != n_tok or p_vec.size != n_tok:
            raise EvalError(f"Eval shard {s_idx} {pass_key} coordinate length mismatch vs scored_tokens={n_tok}")
        if n_tok > 0:
            if not set(r_vec.tolist()).issubset(owned_set):
                raise EvalError(f"Eval shard {s_idx} {pass_key} emitted row indices outside its assigned slice")
            if int(p_vec.min()) < 0 or np.any(p_vec >= pred_lens[r_vec]):
                raise EvalError(f"Eval shard {s_idx} {pass_key} emitted out-of-range token positions")
            if bool(score_mask_np[r_vec, p_vec].any()):
                raise EvalError(f"Eval shard {s_idx} {pass_key} has overlapping (row, pos) coordinates")
            # Detect intra-shard duplicate (row, pos) pairs
            flat_coords = r_vec * pred_len + p_vec
            if np.unique(flat_coords).size != flat_coords.size:
                raise EvalError(f"Eval shard {s_idx} {pass_key} contains duplicate (row, pos) coordinates")
            score_mask_np[r_vec, p_vec] = True

        for key, dt in SCORED_ARRAY_SPECS:
            akey = f"{prefix}_{key}"
            if akey not in arrs:
                raise EvalError(f"Eval shard {s_idx} {pass_key} missing required array {akey!r}")
            vec = np.asarray(arrs[akey], dtype=dt).reshape(-1)
            if vec.size != n_tok:
                raise EvalError(f"Eval shard {s_idx} {pass_key} array {akey!r} length {vec.size} != {n_tok}")
            if key in _FLOAT_ARRAY_KEYS and n_tok > 0 and not bool(np.isfinite(vec).all()):
                raise EvalError(f"Eval shard {s_idx} {pass_key} contains non-finite values in {akey!r}")
            if n_tok > 0:
                scored[key][r_vec, p_vec] = vec

    if not bool(score_mask_np.any()):
        raise EvalError(f"Zero scored tokens evaluated after merging shards for {pass_key}")

    # Collect per-pass metadata consistent across active shards
    tensors_applied = a8_matrices = 0
    a8_block_size: int | None = None
    skipped_tables: list[str] = []
    has_flips = False
    merged_flips: list[dict[str, Any]] = []
    for meta, _arrs in shards:
        pm_s = meta["passes"][pass_key]
        if str(pm_s["status"]) == "ok":
            tensors_applied = int(meta["tensors_applied"])
            a8_matrices = int(meta["a8_matrices"])
            if meta.get("a8_block_size") is not None:
                a8_block_size = int(meta["a8_block_size"])
            if "flips" in pm_s and pm_s["flips"] is not None:
                has_flips = True
                merged_flips.extend(pm_s["flips"])
        for st_name in meta.get("skipped_tables") or ():
            if st_name not in skipped_tables:
                skipped_tables.append(str(st_name))

    out_pass: dict[str, Any] = {
        "scored": scored,
        "score_mask_np": score_mask_np,
        "eff_bs": eff_bs,
        "tensors_applied": tensors_applied,
        "a8_matrices": a8_matrices,
        **({"a8_block_size": a8_block_size} if a8_block_size is not None else {}),
        "skipped_tables": skipped_tables,
        "row_lens": row_lens_full,
    }
    if has_flips:
        merged_flips.sort(key=lambda rec: (int(rec["row"]), int(rec["pos"])))
        out_pass["flips"] = merged_flips
    return out_pass, False


def _check_merged_score_masks(
    r1: dict[str, Any],
    r2: dict[str, Any] | None,
    score_mask_1: torch.Tensor,
    score_mask_2: torch.Tensor | None,
) -> None:
    """Check completed passes against the leader's masks, independent of the worker plan file."""
    if not np.array_equal(r1["score_mask_np"], score_mask_1.detach().cpu().numpy()):
        raise EvalError("Eval shard pass1 score mask mismatch against the original evaluation plan")
    if r2 is not None and (
        score_mask_2 is None or not np.array_equal(r2["score_mask_np"], score_mask_2.detach().cpu().numpy())
    ):
        raise EvalError("Eval shard pass2 score mask mismatch against the original evaluation plan")


def merge_shard_payloads(
    shard_paths: list[Path],
    *,
    plan_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[str], bool, int]:
    """Validate and merge all shard ``.npz`` payloads into exact single-GPU-equivalent pass dicts.

    Returns ``(r1, r2, merge_warnings, in_sample_warning, layers_evaluated)``.
    """
    if not shard_paths:
        raise EvalError("No eval shard files provided to merge")

    loaded = [load_shard_payload(Path(p)) for p in shard_paths]
    expected_m = int(plan_meta["num_shards"]) if isinstance(plan_meta, dict) and "num_shards" in plan_meta else int(loaded[0][0].get("num_shards", 0))
    if expected_m < 1 or len(loaded) != expected_m:
        raise EvalError(f"Eval shard count mismatch: found {len(loaded)} shard(s), expected {expected_m}")

    by_idx: dict[int, tuple[dict[str, Any], dict[str, np.ndarray]]] = {}
    for meta, arrs in loaded:
        s_idx = meta.get("shard_idx")
        s_num = meta.get("num_shards")
        if isinstance(s_idx, bool) or not isinstance(s_idx, int) or s_idx < 0 or s_idx >= expected_m:
            raise EvalError(f"Invalid shard_idx {s_idx!r} (expected 0..{expected_m - 1})")
        if isinstance(s_num, bool) or not isinstance(s_num, int) or s_num != expected_m:
            raise EvalError(f"Shard {s_idx} num_shards={s_num!r} != expected {expected_m}")
        if s_idx in by_idx:
            raise EvalError(f"Duplicate eval shard_idx {s_idx}")
        by_idx[s_idx] = (meta, arrs)

    ordered = [by_idx[i] for i in range(expected_m)]
    ref_meta = ordered[0][0]

    shared_keys = (
        "plan_signature",
        "orig_model",
        "quant_model",
        "activation",
        "dtype",
        "score_tokens_mode",
        "layers_evaluated",
        "in_sample_warning",
    )
    for key in shared_keys:
        if key not in ref_meta:
            raise EvalError(f"Eval shard 0 missing required metadata key {key!r}")
    for s_idx, (meta, _arrs) in enumerate(ordered[1:], start=1):
        for key in shared_keys:
            if meta.get(key) != ref_meta.get(key):
                raise EvalError(
                    f"Eval shard metadata mismatch on {key!r}: shard 0 has {ref_meta.get(key)!r} "
                    f"!= shard {s_idx} {meta.get(key)!r}"
                )

    if isinstance(plan_meta, dict):
        for key in ("plan_signature", "orig_model", "quant_model", "activation", "dtype", "score_tokens_mode", "kl_mask_mode"):
            if key in plan_meta and ref_meta.get(key) != plan_meta.get(key):
                raise EvalError(
                    f"Eval shard {key!r} mismatch vs plan: got {ref_meta.get(key)!r} != expected {plan_meta.get(key)!r}"
                )
        if "sim_tp" in plan_meta and int(ref_meta.get("sim_tp", 1)) != int(plan_meta["sim_tp"]):
            raise EvalError(
                f"Eval shard 'sim_tp' mismatch vs plan: got {ref_meta.get('sim_tp', 1)!r} != expected {plan_meta['sim_tp']!r}"
            )
    if "kl_mask_mode" in ref_meta or any("kl_mask_mode" in m for m, _ in ordered[1:]):
        ref_km = ref_meta.get("kl_mask_mode")
        for s_idx, (meta, _arrs) in enumerate(ordered[1:], start=1):
            if meta.get("kl_mask_mode") != ref_km:
                raise EvalError(
                    f"Eval shard metadata mismatch on 'kl_mask_mode': shard 0 has {ref_km!r} "
                    f"!= shard {s_idx} {meta.get('kl_mask_mode')!r}"
                )
    ref_stp = int(ref_meta.get("sim_tp", 1))
    for s_idx, (meta, _arrs) in enumerate(ordered[1:], start=1):
        if int(meta.get("sim_tp", 1)) != ref_stp:
            raise EvalError(
                f"Eval shard metadata mismatch on 'sim_tp': shard 0 has {ref_stp!r} != shard {s_idx} {meta.get('sim_tp', 1)!r}"
            )

    # Verify tensors_applied / a8_matrices / a8_block_size match across all shards that actually executed a pass
    active_ta: tuple[int, int, int | None] | None = None
    for s_idx, (meta, _arrs) in enumerate(ordered):
        passes = meta.get("passes") or {}
        if any(isinstance(pm, dict) and pm.get("status") == "ok" for pm in passes.values()):
            blk = int(meta["a8_block_size"]) if meta.get("a8_block_size") is not None else None
            triple = (int(meta["tensors_applied"]), int(meta["a8_matrices"]), blk)
            if active_ta is None:
                active_ta = triple
            elif triple != active_ta:
                raise EvalError(
                    f"Eval shard {s_idx} (tensors_applied, a8_matrices, a8_block_size)={triple} != {active_ta}"
                )

    exp_p1 = plan_meta.get("pass1") if isinstance(plan_meta, dict) else None
    exp_p2 = plan_meta.get("pass2") if isinstance(plan_meta, dict) else None

    r1, _p1_oom = _reconstruct_pass_from_shards(ordered, pass_key="pass1", prefix="p1", expected_pass=exp_p1)
    assert r1 is not None

    has_p2_flags = [("pass2" in (m.get("passes") or {})) for m, _ in ordered]
    if any(has_p2_flags) and not all(has_p2_flags):
        raise EvalError("Inconsistent pass2 presence across eval shards")
    want_p2 = bool(has_p2_flags[0]) or (exp_p2 is not None)

    merge_warnings: list[str] = []
    r2: dict[str, Any] | None = None
    if want_p2:
        if not has_p2_flags[0]:
            raise EvalError("Eval shards are missing expected pass2 metadata")
        r2, p2_oom = _reconstruct_pass_from_shards(ordered, pass_key="pass2", prefix="p2", expected_pass=exp_p2)
        if p2_oom:
            merge_warnings.append(OOM_PASS2_WARNING)

    return r1, r2, merge_warnings, bool(ref_meta["in_sample_warning"]), int(ref_meta["layers_evaluated"])


def _default_worker_device_and_env(gpu_id: str) -> tuple[str, dict[str, str]]:
    return "cuda:0", {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu_id)}


def save_shard_plan(
    plan_dir: Path,
    *,
    plan_meta: dict[str, Any],
    ids_1: torch.Tensor,
    score_mask_1: torch.Tensor,
    ids_2: torch.Tensor | None,
    score_mask_2: torch.Tensor | None,
) -> Path:
    """Write split JSON metadata + ``weights_only=True`` tensor file for shard workers."""
    plan_dir.mkdir(parents=True, exist_ok=True)
    tensors_path = plan_dir / "plan_tensors.pt"
    tensor_dict: dict[str, torch.Tensor] = {
        "ids_1": ids_1.detach().cpu().contiguous(),
        "score_mask_1": score_mask_1.detach().cpu().contiguous(),
    }
    if ids_2 is not None and score_mask_2 is not None:
        tensor_dict["ids_2"] = ids_2.detach().cpu().contiguous()
        tensor_dict["score_mask_2"] = score_mask_2.detach().cpu().contiguous()
    from fitq.convert.runtime.atomic import atomic_torch_save, atomic_write_json

    atomic_torch_save(tensor_dict, tensors_path)

    meta_path = plan_dir / "plan_meta.json"
    meta_out = {**plan_meta, "tensors_file": tensors_path.name}
    atomic_write_json(meta_path, meta_out, sort_keys=True)
    return meta_path


def load_shard_plan(plan_meta_path: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Load split shard plan JSON metadata and ``weights_only=True`` tensors."""
    mp = Path(plan_meta_path)
    if not mp.is_file():
        raise EvalError(f"Shard plan metadata not found: {mp}")
    try:
        meta = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise EvalError(f"Failed to read shard plan {mp}: {e}") from None
    if not isinstance(meta, dict) or meta.get("format") != EVAL_SHARD_PLAN_FORMAT:
        raise EvalError(f"Invalid shard plan format in {mp}")
    tp = mp.parent / str(meta.get("tensors_file", "plan_tensors.pt"))
    if not tp.is_file():
        raise EvalError(f"Shard plan tensors file not found: {tp}")
    tensors = torch.load(tp, weights_only=True)
    if not isinstance(tensors, dict):
        raise EvalError(f"Invalid shard plan tensors payload in {tp}")
    return meta, tensors


def run_sharded_eval(
    *,
    gpu_ids: list[str],
    orig_dir: Path,
    quant_path: Path,
    ids_1: torch.Tensor,
    score_mask_1: torch.Tensor,
    text_info_1: dict[str, Any],
    ids_2: torch.Tensor | None,
    score_mask_2: torch.Tensor | None,
    text_info_2: dict[str, Any] | None,
    dual_pass: bool,
    batch_size: int | None,
    logit_chunk: int,
    activation: str,
    sim_tp: int = 1,
    dtype: str,
    model_settings: str | Path | None,
    trust_remote_code: bool,
    extract_row_lens_fn: Callable[[torch.Tensor, dict], list[int]],
    quiet: bool = False,
    shard_tmp_dir: str | Path | None = None,
    collect_flips: bool = False,
    max_host_ram_bytes: int | None = None,
    ref_cache: str | Path | Any | None = "auto",
    worker_device_env_fn: Callable[[str], tuple[str, dict[str, str]]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[str], bool, int, int] | None:
    """Orchestrate multi-GPU sharded ``fitq eval`` across ``gpu_ids`` in a cleaned temp dir.

    Returns ``(r1, r2, merge_warnings, in_sample_warning, layers_evaluated, eff_shards)``,
    or ``None`` if only ``<= 1`` batch exists across all passes (so caller should run in-process).
    """
    stagger_s = parse_stagger_seconds()

    n1 = int(ids_1.shape[0])
    s1 = int(ids_1.shape[1])
    if batch_size is not None:
        if int(batch_size) < 1:
            raise EvalError(f"--batch-size must be >= 1, got {batch_size}")
        eff_bs_1 = int(batch_size)
    else:
        eff_bs_1 = 1
    row_lens_1 = extract_row_lens_fn(ids_1, text_info_1)

    n2 = int(ids_2.shape[0]) if (dual_pass and ids_2 is not None) else 0
    s2 = int(ids_2.shape[1]) if (dual_pass and ids_2 is not None) else 0
    eff_bs_2 = eff_bs_1 if (dual_pass and ids_2 is not None) else 0
    row_lens_2 = extract_row_lens_fn(ids_2, text_info_2) if (dual_pass and ids_2 is not None and text_info_2 is not None) else []

    raw_ranges_1 = compute_batch_aligned_ranges(n1, len(gpu_ids), eff_bs_1, row_lens=row_lens_1)
    active_1 = sum(1 for a, b in raw_ranges_1 if b > a)
    raw_ranges_2 = compute_batch_aligned_ranges(n2, len(gpu_ids), eff_bs_2, row_lens=row_lens_2) if (dual_pass and ids_2 is not None) else []
    active_2 = sum(1 for a, b in raw_ranges_2 if b > a) if raw_ranges_2 else 0
    m_spawn = max(active_1, active_2)
    if m_spawn <= 1:
        return None

    use_gpus = list(gpu_ids[:m_spawn])
    ranges_1 = compute_batch_aligned_ranges(n1, m_spawn, eff_bs_1, row_lens=row_lens_1)
    ranges_2 = compute_batch_aligned_ranges(n2, m_spawn, eff_bs_2, row_lens=row_lens_2) if (dual_pass and ids_2 is not None) else None
    if ranges_2 is not None:
        ranges_1, ranges_2 = balance_cross_pass_ranges(
            [ranges_1, ranges_2],
            [
                [slice_compute_cost(a, b, eff_bs_1, row_lens_1, s1) for a, b in ranges_1],
                [slice_compute_cost(a, b, eff_bs_2, row_lens_2, s2) for a, b in ranges_2],
            ],
        )

    pass1_plan: dict[str, Any] = {
        "pass_name": "standard_4k" if dual_pass else None,
        "total_rows": n1,
        "seq_len": s1,
        "eff_bs": eff_bs_1,
        "trimmed_ids_sha256": str(text_info_1["trimmed_ids_sha256"]),
        "ids_sha256": str(text_info_1.get("ids_sha256", text_info_1["trimmed_ids_sha256"])),
        "sha256": str(text_info_1["sha256"]),
        "ranges": [[int(a), int(b)] for a, b in ranges_1],
        "row_token_sha256s": [row_slice_sha256(ids_1, row_lens_1, a, b) for a, b in ranges_1],
        "row_lengths": row_lens_1,
        "row_categories": text_info_1.get("row_categories"),
        "row_sub_domains": text_info_1.get("row_sub_domains"),
        "row_sub_langs": text_info_1.get("row_sub_langs"),
        "score_tokens_mode": str(text_info_1["score_tokens_mode"]),
        "unpacked_single_doc": bool(text_info_1.get("unpacked_single_doc", False)),
    }
    pass2_plan: dict[str, Any] | None = None
    if dual_pass and ids_2 is not None and text_info_2 is not None and ranges_2 is not None:
        pass2_plan = {
            "pass_name": "long_16k",
            "total_rows": n2,
            "seq_len": s2,
            "eff_bs": eff_bs_2,
            "trimmed_ids_sha256": str(text_info_2["trimmed_ids_sha256"]),
            "ids_sha256": str(text_info_2.get("ids_sha256", text_info_2["trimmed_ids_sha256"])),
            "sha256": str(text_info_2["sha256"]),
            "ranges": [[int(a), int(b)] for a, b in ranges_2],
            "row_token_sha256s": [row_slice_sha256(ids_2, row_lens_2, a, b) for a, b in ranges_2],
            "row_lengths": row_lens_2,
            "row_categories": text_info_2.get("row_categories"),
            "row_sub_domains": text_info_2.get("row_sub_domains"),
            "row_sub_langs": text_info_2.get("row_sub_langs"),
            "score_tokens_mode": str(text_info_2["score_tokens_mode"]),
            "unpacked_single_doc": bool(text_info_2.get("unpacked_single_doc", False)),
        }

    kl_mask_mode_val = str(
        text_info_1.get("kl_mask_mode", "off" if str(text_info_1["score_tokens_mode"]) == "all" else "auto")
    )
    plan_sig = compute_plan_signature(
        orig_model=orig_dir,
        quant_model=quant_path,
        activation=activation,
        sim_tp=int(sim_tp),
        dtype=dtype,
        score_tokens_mode=str(text_info_1["score_tokens_mode"]),
        kl_mask_mode=kl_mask_mode_val,
        dual_pass=bool(dual_pass and pass2_plan is not None),
        pass1_meta=pass1_plan,
        pass2_meta=pass2_plan,
    )
    plan_meta: dict[str, Any] = {
        "format": EVAL_SHARD_PLAN_FORMAT,
        "plan_signature": plan_sig,
        "orig_model": str(orig_dir.resolve()),
        "quant_model": str(quant_path.resolve()),
        "activation": activation,
        "sim_tp": int(sim_tp),
        "dtype": dtype,
        "score_tokens_mode": str(text_info_1["score_tokens_mode"]),
        "kl_mask_mode": kl_mask_mode_val,
        "dual_pass": bool(dual_pass and pass2_plan is not None),
        "num_shards": m_spawn,
        "collect_flips": bool(collect_flips),
        **({"max_host_ram_bytes": int(max_host_ram_bytes)} if max_host_ram_bytes is not None else {}),
        "pass1": pass1_plan,
        "pass2": pass2_plan,
    }

    if not quiet:
        pass_desc = f"{n1}@{s1} + {n2}@{s2}" if pass2_plan is not None else f"{n1}@{s1}"
        print(
            f"[fitq eval] sharding {pass_desc} across {m_spawn} GPU(s) ({','.join(use_gpus)}), "
            f"batch_size={eff_bs_1}" + (f"/{eff_bs_2}" if pass2_plan is not None else ""),
            flush=True,
        )

    tmp_base: str | None = None
    if shard_tmp_dir is not None:
        base_p = Path(shard_tmp_dir)
        base_p.mkdir(parents=True, exist_ok=True)
        tmp_base = str(base_p)

    dev_env_fn = _default_worker_device_and_env if worker_device_env_fn is None else worker_device_env_fn

    prev_sigterm = None
    install_sigterm = hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread()
    if install_sigterm:
        def _on_sigterm(_signum, _frame):
            raise SystemExit(143)
        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)

    try:
        with tempfile.TemporaryDirectory(prefix="fitq_eval_shards_", dir=tmp_base) as td:
            td_path = Path(td)
            try:
                plan_meta_path = save_shard_plan(
                    td_path,
                    plan_meta=plan_meta,
                    ids_1=ids_1,
                    score_mask_1=score_mask_1,
                    ids_2=ids_2 if pass2_plan is not None else None,
                    score_mask_2=score_mask_2 if pass2_plan is not None else None,
                )
                shard_paths = [td_path / f"shard_{k}_of_{m_spawn}.npz" for k in range(m_spawn)]
                procs: list[tuple[int, str, subprocess.Popen]] = []
                try:
                    for k, gid in enumerate(use_gpus):
                        if k > 0 and stagger_s > 0.0:
                            time.sleep(stagger_s)
                        w_dev, w_env = dev_env_fn(gid)
                        from fitq.eval_ref_cache import EvalRefCache as _EvalRefCache

                        rc_arg = (
                            ("auto" if ref_cache.mode == "auto" else str(ref_cache.cache_dir))
                            if isinstance(ref_cache, _EvalRefCache)
                            else ("auto" if ref_cache is None else str(ref_cache))
                        )
                        worker_argv = [
                            "--orig", str(orig_dir),
                            "--quant", str(quant_path),
                            "--activation", activation,
                            "--sim-tp", str(int(sim_tp)),
                            "--dtype", dtype,
                            "--logit-chunk", str(int(logit_chunk)),
                            "--device", w_dev,
                            "--ref-cache", rc_arg,
                            "--_shard", f"{k}/{m_spawn}",
                            "--_shard-plan", str(plan_meta_path),
                            "--_shard-out", str(shard_paths[k]),
                        ]
                        if model_settings is not None:
                            worker_argv.extend(["--model-settings", str(model_settings)])
                        if trust_remote_code:
                            worker_argv.append("--trust-remote-code")
                        if quiet:
                            worker_argv.append("--_quiet")
                        proc = spawn_stage("fitq.eval", worker_argv, extra_env=w_env)
                        procs.append((k, gid, proc))

                    pending = list(procs)
                    while pending:
                        still_running: list[tuple[int, str, subprocess.Popen]] = []
                        for k, gid, proc in pending:
                            rc = proc.poll()
                            if rc is None:
                                still_running.append((k, gid, proc))
                            elif rc != 0:
                                terminate_procs([p for _, _, p in procs if p is not proc])
                                raise EvalError(
                                    f"fitq eval shard {k}/{m_spawn} (gpu={gid}) failed with exit code {rc}"
                                )
                        pending = still_running
                        if pending:
                            try:
                                pending[0][2].wait(timeout=0.2)
                            except subprocess.TimeoutExpired:
                                pass
                except BaseException:
                    terminate_procs([p for _, _, p in procs])
                    raise

                r1, r2, merge_warnings, in_sample_warning, layers_evaluated = merge_shard_payloads(
                    shard_paths, plan_meta=plan_meta
                )
                _check_merged_score_masks(r1, r2, score_mask_1, score_mask_2)
                return r1, r2, merge_warnings, in_sample_warning, layers_evaluated, m_spawn
            finally:
                from fitq.convert.shared_experts import cleanup_shared_experts_at

                cleanup_shared_experts_at(td_path)
    finally:
        if install_sigterm and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


def run_eval_shard_worker(
    *,
    shard_spec: str,
    shard_out: Path,
    shard_plan: Path | None,
    orig_dir: Path,
    quant_path: Path,
    activation: str,
    sim_tp: int = 1,
    dtype: str,
    dev: torch.device,
    dt: torch.dtype,
    dev_str: str,
    logit_chunk: int,
    model_settings: str | Path | None,
    trust_remote_code: bool = False,
    ref_cache: str | Path | Any | None = "auto",
    quiet: bool,
    run_passes_fn: Callable[..., list[dict[str, Any] | None]],
    check_overlap_fn: Callable[..., bool],
    standalone_plan: tuple[dict[str, Any], dict[str, torch.Tensor]] | None = None,
) -> Path:
    """Execute one shard worker (Pass 1 + optional Pass 2) and save its compact ``.npz`` payload."""
    import inspect
    from fitq.convert.families import load_arch
    from fitq.eval_weights import reader_device
    from fitq.format.container import HxFile

    disable_matmul_tf32()
    k, m = parse_shard_spec(shard_spec)
    if shard_plan is not None:
        plan_meta, plan_tensors = load_shard_plan(shard_plan)
    elif standalone_plan is not None:
        plan_meta, plan_tensors = standalone_plan
    else:
        raise EvalError("Shard worker requires --_shard-plan or standalone plan data")

    if int(plan_meta.get("num_shards", -1)) != m:
        raise EvalError(
            f"Shard worker num_shards mismatch: --_shard {shard_spec!r} vs plan num_shards={plan_meta.get('num_shards')}"
        )
    if str(orig_dir.resolve()) != str(plan_meta.get("orig_model")):
        raise EvalError(f"Shard worker orig_model mismatch: {orig_dir.resolve()} != {plan_meta.get('orig_model')}")
    if str(quant_path.resolve()) != str(plan_meta.get("quant_model")):
        raise EvalError(f"Shard worker quant_model mismatch: {quant_path.resolve()} != {plan_meta.get('quant_model')}")
    if activation != str(plan_meta.get("activation")):
        raise EvalError(f"Shard worker activation mismatch: {activation!r} != {plan_meta.get('activation')!r}")
    if int(sim_tp) != int(plan_meta.get("sim_tp", 1)):
        raise EvalError(f"Shard worker sim_tp mismatch: {sim_tp!r} != {plan_meta.get('sim_tp', 1)!r}")
    if dtype != str(plan_meta.get("dtype")):
        raise EvalError(f"Shard worker dtype mismatch: {dtype!r} != {plan_meta.get('dtype')!r}")

    p1_plan = plan_meta["pass1"]
    p2_plan = plan_meta.get("pass2") if plan_meta.get("dual_pass") else None
    ids_1 = plan_tensors.get("ids_1")
    p1_sha = _verify_shard_tokens(p1_plan, ids_1, k, "pass1")
    score_mask_1 = plan_tensors["score_mask_1"]
    ids_2 = plan_tensors.get("ids_2") if p2_plan is not None else None
    if p2_plan is not None:
        p2_sha = _verify_shard_tokens(p2_plan, ids_2, k, "pass2")
    score_mask_2 = plan_tensors.get("score_mask_2") if p2_plan is not None else None

    arch = load_arch(orig_dir, device=dev, dtype=dt, settings=model_settings)
    arch.expert_taps_alloc = False
    if quiet:
        arch.offload_log = lambda _m: None
    if (
        os.name == "posix"
        and m >= 2
        and shard_plan is not None
        and getattr(arch, "moe", False)
        and hasattr(arch, "configure_shared_experts")
        and getattr(arch, "offload_experts", "auto") != "never"
    ):
        from fitq.convert.shared_experts import attach_peer_shared_experts, estimate_layer_expert_bytes

        est_b = estimate_layer_expert_bytes(arch)
        # Under A8 BF16, a layer's orig blob (1x) + quantized hi/lo blob (2x) total ~3x est_b across 2 blobs.
        slot_b = int(est_b * 1.5) if (activation == "a8" and dt == torch.bfloat16) else est_b
        attach_peer_shared_experts(
            arch,
            shard_plan.parent,
            sig=str(plan_meta["plan_signature"])[:24],
            est_layer_bytes=slot_b,
            max_blobs=(2 if est_b >= (8 << 30) else 3),
            log=(lambda _m: None) if (quiet or est_b < (4 << 30)) else print,
        )
        arch.shared_expert_shard = (int(k), int(m))
    takes_app = "app" in inspect.signature(arch.run_layer).parameters
    schedule = list(getattr(arch, "schedule", [(l, 0) for l in range(arch.n_layers)]))

    with HxFile(quant_path, device=reader_device(dev)) as hx:
        in_sample_warning = check_overlap_fn(
            quant_path,
            str(p1_plan["sha256"]),
            ids_sha256=p1_plan.get("ids_sha256"),
            trimmed_ids_sha256=p1_plan.get("trimmed_ids_sha256"),
            hx_meta=hx.header.get("meta"),
        )
        lin_names = hx.linear_names()
        r0_1, r1_1 = int(p1_plan["ranges"][k][0]), int(p1_plan["ranges"][k][1])
        r0_2 = r1_2 = 0
        if p2_plan is not None:
            r0_2, r1_2 = int(p2_plan["ranges"][k][0]), int(p2_plan["ranges"][k][1])
        has_p1_slice = r1_1 > r0_1
        has_p2_slice = bool(p2_plan is not None and ids_2 is not None and score_mask_2 is not None and r1_2 > r0_2)

        if has_p1_slice or has_p2_slice:
            def _make_spec(p_plan: dict[str, Any], p_ids: torch.Tensor, p_mask: torch.Tensor, r0: int, r1: int, allow_oom: bool) -> dict[str, Any]:
                ids_s = p_ids[r0:r1].contiguous()
                mask_s = p_mask[r0:r1].contiguous()
                row_lens_s = [int(x) for x in p_plan["row_lengths"][r0:r1]]
                ti_s = {
                    "rows": r1 - r0,
                    "seq_len": int(p_plan["seq_len"]),
                    "scored_tokens": int(mask_s.sum().item()),
                    "total_valid_tokens": int(sum(max(0, ln - 1) for ln in row_lens_s)),
                    "score_tokens_mode": str(p_plan["score_tokens_mode"]),
                    "unpacked_single_doc": bool(p_plan["unpacked_single_doc"]),
                    "row_lengths": row_lens_s,
                }
                base_pname = p_plan.get("pass_name")
                pname_tag = f"{base_pname}:shard{k}/{m}" if base_pname else f"shard{k}/{m}"
                return {
                    "ids": ids_s,
                    "score_mask": mask_s,
                    "text_info": ti_s,
                    "batch_size": int(p_plan["eff_bs"]),
                    "pass_name": pname_tag,
                    "allow_oom": allow_oom,
                }

            fused_specs: list[dict[str, Any]] = []
            idx_p1 = idx_p2 = -1
            if has_p1_slice:
                idx_p1 = len(fused_specs)
                fused_specs.append(_make_spec(p1_plan, ids_1, score_mask_1, r0_1, r1_1, allow_oom=False))
            if has_p2_slice:
                assert p2_plan is not None and ids_2 is not None and score_mask_2 is not None
                idx_p2 = len(fused_specs)
                fused_specs.append(_make_spec(p2_plan, ids_2, score_mask_2, r0_2, r1_2, allow_oom=True))
            sig_p = inspect.signature(run_passes_fn).parameters
            passes_extra: dict[str, Any] = {}
            if "num_shards" in sig_p:
                passes_extra["num_shards"] = m
            if "sim_tp" in sig_p:
                passes_extra["sim_tp"] = int(sim_tp)
            if bool(plan_meta.get("collect_flips")) and "collect_flips" in sig_p:
                passes_extra["collect_flips"] = True
            if "max_host_ram_bytes" in sig_p and plan_meta.get("max_host_ram_bytes") is not None:
                passes_extra["max_host_ram_bytes"] = int(plan_meta["max_host_ram_bytes"])
                if shard_plan is not None and "spill_tmp_dir" in sig_p:
                    passes_extra["spill_tmp_dir"] = shard_plan.parent
            if "ref_cache_store" in sig_p:
                from fitq.eval_ref_cache import resolve_ref_cache as _resolve_ref_cache

                passes_extra["ref_cache_store"] = _resolve_ref_cache(ref_cache, quiet=quiet)
            if "orig_dir" in sig_p:
                passes_extra["orig_dir"] = orig_dir
            if "model_settings" in sig_p:
                passes_extra["model_settings"] = model_settings
            if "trust_remote_code" in sig_p:
                passes_extra["trust_remote_code"] = bool(trust_remote_code)
            fused_res = run_passes_fn(
                arch, hx, lin_names,
                pass_specs=fused_specs,
                takes_app=takes_app, schedule=schedule,
                logit_chunk=logit_chunk, activation=activation,
                dev=dev, dt=dt, dtype=dtype,
                orig_name=orig_dir.name, quant_name=quant_path.name, dev_str=dev_str, quiet=quiet,
                release_untied_embed=True,
                **passes_extra,
            )
            r1_res = fused_res[idx_p1] if idx_p1 >= 0 else None
            p1_status = "ok" if r1_res is not None else "empty"
            if idx_p2 >= 0:
                r2_res = fused_res[idx_p2]
                p2_status = "ok" if r2_res is not None else "oom"
            else:
                r2_res, p2_status = None, "empty"
        else:
            r1_res, p1_status = None, "empty"
            r2_res, p2_status = None, "empty"

    passes_meta: dict[str, Any] = {}
    all_arrays: dict[str, np.ndarray] = {}

    p1_meta_out, p1_arrs = pack_pass_result(
        "p1",
        r1_res,
        pass_name=p1_plan.get("pass_name"),
        status=p1_status,
        total_rows=int(p1_plan["total_rows"]),
        seq_len=int(p1_plan["seq_len"]),
        eff_bs=int(p1_plan["eff_bs"]),
        trimmed_ids_sha256=str(p1_plan["trimmed_ids_sha256"]),
        r0=r0_1,
        r1=r1_1,
        row_token_sha256=p1_sha,
        row_lengths=[int(x) for x in p1_plan["row_lengths"][r0_1:r1_1]],
        row_categories=_slice_optional_list(p1_plan.get("row_categories"), r0_1, r1_1),
        row_sub_domains=_slice_optional_list(p1_plan.get("row_sub_domains"), r0_1, r1_1),
        row_sub_langs=_slice_optional_list(p1_plan.get("row_sub_langs"), r0_1, r1_1),
    )
    passes_meta["pass1"] = p1_meta_out
    all_arrays.update(p1_arrs)

    if p2_plan is not None:
        p2_meta_out, p2_arrs = pack_pass_result(
            "p2",
            r2_res,
            pass_name=p2_plan.get("pass_name"),
            status=p2_status,
            total_rows=int(p2_plan["total_rows"]),
            seq_len=int(p2_plan["seq_len"]),
            eff_bs=int(p2_plan["eff_bs"]),
            trimmed_ids_sha256=str(p2_plan["trimmed_ids_sha256"]),
            r0=r0_2,
            r1=r1_2,
            row_token_sha256=p2_sha,
            row_lengths=[int(x) for x in p2_plan["row_lengths"][r0_2:r1_2]],
            row_categories=_slice_optional_list(p2_plan.get("row_categories"), r0_2, r1_2),
            row_sub_domains=_slice_optional_list(p2_plan.get("row_sub_domains"), r0_2, r1_2),
            row_sub_langs=_slice_optional_list(p2_plan.get("row_sub_langs"), r0_2, r1_2),
        )
        passes_meta["pass2"] = p2_meta_out
        all_arrays.update(p2_arrs)

    tensors_applied = int(r1_res["tensors_applied"]) if r1_res is not None else (int(r2_res["tensors_applied"]) if r2_res is not None else 0)
    a8_matrices = int(r1_res["a8_matrices"]) if r1_res is not None else (int(r2_res["a8_matrices"]) if r2_res is not None else 0)
    a8_block_size = (
        r1_res.get("a8_block_size") if r1_res is not None
        else (r2_res.get("a8_block_size") if r2_res is not None else None)
    )
    skipped_tables: list[str] = []
    for res_p in (r1_res, r2_res):
        if res_p is not None:
            for st_name in res_p.get("skipped_tables") or ():
                if st_name not in skipped_tables:
                    skipped_tables.append(str(st_name))

    shard_meta: dict[str, Any] = {
        "format": EVAL_SHARD_FORMAT,
        "shard_idx": k,
        "num_shards": m,
        "plan_signature": str(plan_meta["plan_signature"]),
        "orig_model": str(orig_dir.resolve()),
        "quant_model": str(quant_path.resolve()),
        "activation": activation,
        "sim_tp": int(sim_tp),
        "dtype": dtype,
        "score_tokens_mode": str(plan_meta["score_tokens_mode"]),
        "kl_mask_mode": str(
            plan_meta.get("kl_mask_mode", "off" if str(plan_meta["score_tokens_mode"]) == "all" else "auto")
        ),
        "layers_evaluated": len(schedule),
        "tensors_applied": tensors_applied,
        "a8_matrices": a8_matrices,
        **({"a8_block_size": int(a8_block_size)} if a8_block_size is not None else {}),
        "skipped_tables": skipped_tables,
        "in_sample_warning": bool(in_sample_warning),
        "warnings": [],
        "passes": passes_meta,
    }
    save_shard_payload(shard_out, shard_meta, all_arrays)
    return shard_out

