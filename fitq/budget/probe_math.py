# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Pure-math stand-in quantization, floor-cancelling 2-point curve fitting, and regime interpolation for auto_sensitivity."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import shutil
from typing import Any, Callable
import warnings

import torch
from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info   # honours a memory-fraction cap

from fitq.budget.rules import WIDTH_MSE, WIDTH_ORDER

SHARD_FORMAT = "fitq-sensitivity-shard/2"
CLEAN_CACHE_FORMAT = "fitq-sens-clean-cache/1"
CLEAN_SHARD_FORMAT = "fitq-sens-clean-shard/1"
CLEAN_ROUTE_FORMAT = "fitq-sens-clean-route/1"
_DTYPE_BY_STR: dict[str, torch.dtype] = {
    "torch.float32": torch.float32, "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16, "torch.float64": torch.float64,
}
ADAPTIVE_ROUTE_MIN_HITS = 10
ADAPTIVE_ROUTE_TAIL_FRAC = 0.05
ADAPTIVE_ROUTE_SPEARMAN_TARGET = 0.99
ADAPTIVE_ROUTE_DEAD_EXPERT_SPEARMAN = 0.995
ADAPTIVE_ROUTE_DEAD_EXPERT_CONSECUTIVE = 2


class AutoSensitivityError(ValueError):
    """Hard refusal for invalid auto-sensitivity inputs, unmatched units, or non-finite measurements."""

TRUNK_PROBE_BITS = 5
SENSITIVITY_MODES: tuple[str, ...] = ("2pt-fp32", "1pt-legacy")
DEFAULT_SENSITIVITY_MODE = "2pt-fp32"

# Gaussian-sigma clipped rotated stand-in probe specs: name -> (qmax, clip_sigma)
PROBE_SPECS: dict[str, tuple[float, float]] = {
    "t2p5_eq": (4.0, 2.55),   # realized post-RHT rel_mse ~ 0.0355 (matches t2p5 = 0.03520)
    "t3_eq": (6.0, 2.88),     # realized post-RHT rel_mse ~ 0.0198 (matches t3   = 0.01910)
    "t4_eq": (15.0, 3.55),    # realized post-RHT rel_mse ~ 0.0047 (matches t4   = 0.00452)
    "t5_eq": (31.0, 3.85),    # realized post-RHT rel_mse ~ 0.00116 (matches t5  = 0.00115)
}
PROBE_PAIRS: dict[str, dict[str, str]] = {
    "t2p5_t5": {"low_mlp": "t2p5_eq", "low_attn": "t3_eq", "high": "t5_eq"},
    "t3_t5": {"low_mlp": "t3_eq", "low_attn": "t3_eq", "high": "t5_eq"},
    "t2p5_t4": {"low_mlp": "t2p5_eq", "low_attn": "t3_eq", "high": "t4_eq"},
}
DEFAULT_PROBE_PAIR = "t2p5_t5"

GAMMA_DEFAULT = 0.50
GAMMA_MIN = 0.25
GAMMA_MAX = 1.35

ROLE_GROUPS_2PT: tuple[str, ...] = ("attn", "mlp", "experts_down", "experts_gate_up")

_WIDTH_SORT_ORDER: dict[str, float] = {
    "2": 2.0, "2.5": 2.5, "3": 3.0, "3.5": 3.5, "4": 4.0, "t5": 5.0, "t6": 6.0, "8": 8.0,
}


def _rht_signs_batched(count: int, dim: int, seed_base: int, seed_stride: int, device: torch.device) -> torch.Tensor:
    rows = [
        torch.randint(
            0, 2, (dim,), generator=torch.Generator().manual_seed(int(seed_base + i * seed_stride)), dtype=torch.int8
        ) * 2 - 1
        for i in range(count)
    ]
    return torch.stack(rows, dim=0).to(device=device, dtype=torch.float32)


def _standin_scale_from_stats(
    row_amax: torch.Tensor,
    row_std: torch.Tensor | None,
    eff_qmax: float,
    clip_sigma: float | None,
) -> torch.Tensor:
    if clip_sigma is not None:
        assert row_std is not None
        clip_val = torch.where(row_std > 1e-12, float(clip_sigma) * row_std, row_amax)
    else:
        clip_val = row_amax
    return (clip_val / float(eff_qmax)).half().float().clamp_min(1e-30)


def _standin_scale(Wr: torch.Tensor, eff_qmax: float, clip_sigma: float | None) -> torch.Tensor:
    row_amax = Wr.abs().amax(dim=-1, keepdim=True)
    row_std = Wr.std(dim=-1, unbiased=False, keepdim=True) if clip_sigma is not None else None
    return _standin_scale_from_stats(row_amax, row_std, eff_qmax, clip_sigma)


def _rotated_standin_2d_multi(
    W2: torch.Tensor,
    specs: list[tuple[float, float | None]],
    seed: int = 0,
    *,
    rot_out: bool = True,
    chunk_rows: int = 8192,
) -> list[tuple[torch.Tensor, float, float]]:
    """Fused multi-spec 2D rotated stand-in: runs forward RHT, stats, and norm ONCE across all ``specs``."""
    N, K = int(W2.shape[0]), int(W2.shape[1])
    orig_dtype, dev = W2.dtype, W2.device
    from fitq.format.hadamard import RHT
    Ui = RHT(K, seed, device=dev) if (K >= 16 and K % 16 == 0) else None
    Uo = RHT(N, seed + 1, 128, device=dev) if (bool(rot_out) and N >= 16 and N % 16 == 0) else None
    b_out = int(Uo.b) if Uo is not None else 1
    step = max(b_out, (int(chunk_rows) // b_out) * b_out) if Uo is not None else max(1, int(chunk_rows))
    need_std = any(cs is not None for _qm, cs in specs)
    M = len(specs)
    err_accs = [torch.zeros((), dtype=torch.float64, device=dev) for _ in range(M)]
    norm_acc = torch.zeros((), dtype=torch.float64, device=dev)
    outs = [torch.empty_like(W2) for _ in range(M)]
    for r0 in range(0, N, step):
        r1 = min(N, r0 + step)
        Wf = W2[r0:r1].float()
        Wr_in = Ui.fwd(Wf) if Ui is not None else Wf
        Uo_c = None if Uo is None else (Uo if (r0 == 0 and r1 == N) else RHT.from_signs(Uo.signs[r0:r1] < 0, b_out, device=dev))
        Wr = Uo_c.fwd(Wr_in.T).T.contiguous() if Uo_c is not None else Wr_in
        if Uo_c is not None:
            Wr_in = None
        norm_acc += Wf.pow(2).sum(dtype=torch.float64)
        row_amax = Wr.abs().amax(dim=-1, keepdim=True)
        row_std = Wr.std(dim=-1, unbiased=False, keepdim=True) if need_std else None
        for j, (eff_qmax, clip_sigma) in enumerate(specs):
            scale = _standin_scale_from_stats(row_amax, row_std, float(eff_qmax), clip_sigma)
            Qr = (Wr / scale).round().clamp(-float(eff_qmax), float(eff_qmax)) * scale
            Q_in = Uo_c.inv(Qr.T).T if Uo_c is not None else Qr
            Q = Ui.inv(Q_in) if Ui is not None else Q_in
            err_accs[j] += (Q - Wf).pow(2).sum(dtype=torch.float64)
            outs[j][r0:r1] = Q.to(orig_dtype)
            del scale, Qr, Q_in, Q
        del Wf, Wr_in, Wr, row_amax, row_std
    vals = torch.stack([norm_acc, *err_accs]).cpu().tolist()
    norm_sq = float(vals[0])
    return [(outs[j], float(vals[j + 1]), norm_sq) for j in range(M)]


def _rotated_standin_2d(
    W2: torch.Tensor, bits: int = TRUNK_PROBE_BITS, seed: int = 0, *, rot_out: bool = True, chunk_rows: int = 8192,
    qmax: float | None = None, clip_sigma: float | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Rotated-basis uniform stand-in quantization on 2D ``[N, K]`` (supports Gaussian-sigma clipping or amax RTN)."""
    eff_qmax = float(qmax) if qmax is not None else float((1 << (int(bits) - 1)) - 1)
    return _rotated_standin_2d_multi(
        W2, [(eff_qmax, clip_sigma)], seed=seed, rot_out=rot_out, chunk_rows=chunk_rows,
    )[0]


def _parse_standin_expert_batch_env() -> int | None:
    """Parse optional ``FITQ_STANDIN_EXPERT_BATCH`` env cap (raises loudly on non-int or ``<= 0``)."""
    raw = os.environ.get("FITQ_STANDIN_EXPERT_BATCH")
    if raw is None:
        return None
    try:
        limit = int(raw)
        if limit < 1:
            raise ValueError
    except ValueError:
        raise ValueError("FITQ_STANDIN_EXPERT_BATCH must be a positive integer") from None
    return limit


def _resolve_standin_expert_batch(N: int, K: int, expert_batch: int, dev: torch.device) -> int:
    """Resolve effective 3D MoE stand-in batch size: honors ``FITQ_STANDIN_EXPERT_BATCH`` and auto-clamps on tight VRAM (<= 20 GiB free)."""
    step = max(1, int(expert_batch))
    env_limit = _parse_standin_expert_batch_env()
    if env_limit is not None:
        step = min(step, env_limit)
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            free_b, total_b = _cap_mem_get_info(dev)
            cached_free = max(0, int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)))
        except Exception:
            free_b, total_b, cached_free = 0, 0, 0
        avail_b = int(free_b) + cached_free
        if int(total_b) > 0 and avail_b <= (20 << 30):
            # Transient FP32 RHT scratch is ~8x [N, K] fp32 per expert; keep proportional headroom above it.
            headroom_b = min(4 << 30, max(1 << 30, int(total_b * 0.15)))
            usable_b = max(0, avail_b - headroom_b)
            per_expert_b = max(1, 8 * 4 * int(N) * int(K))
            auto_step = max(1, usable_b // per_expert_b)
            step = min(step, auto_step)
    return step


def _rotated_standin_3d_multi(
    W3: torch.Tensor,
    specs: list[tuple[float, float | None]],
    seed: int = 0,
    *,
    rot_out: bool = True,
    expert_batch: int = 32,
    compute_dev: torch.device | None = None,
) -> list[tuple[torch.Tensor, float, float, list[float]]]:
    """Fused multi-spec batched 3D MoE rotated stand-in: runs sign RNG, forward RHT, and norm ONCE."""
    E, N, K = int(W3.shape[0]), int(W3.shape[1]), int(W3.shape[2])
    orig_dtype, out_dev = W3.dtype, W3.device
    dev = compute_dev if (compute_dev is not None and compute_dev.type == "cuda") else out_dev
    # Validate env override up front before any allocations so invalid values fail loudly immediately.
    _parse_standin_expert_batch_env()
    use_rot_in, use_rot_out = (K >= 16 and K % 16 == 0), (bool(rot_out) and N >= 16 and N % 16 == 0)
    from fitq.format.hadamard import hadamard_matrix, pow2_block
    b_in, b_out = (pow2_block(K) if use_rot_in else 1), (pow2_block(N, 128) if use_rot_out else 1)
    H_in = hadamard_matrix(b_in, dev, torch.float32) if use_rot_in else None
    H_out = hadamard_matrix(b_out, dev, torch.float32) if use_rot_out else None
    M = len(specs)
    out_storage_dev = out_dev
    if out_dev.type == "cuda":
        need_b = M * int(W3.numel()) * int(W3.element_size())
        try:
            free_b, total_b = _cap_mem_get_info(out_dev)
            flush_res_b = min(6 << 30, int(total_b * 0.12)) if total_b > 0 else (6 << 30)
            fallback_res_b = min(4 << 30, int(total_b * 0.08)) if total_b > 0 else (4 << 30)
            if free_b < need_b + flush_res_b:
                torch.cuda.empty_cache()
                free_b, _ = _cap_mem_get_info(out_dev)
            if free_b < need_b + fallback_res_b:
                out_storage_dev = torch.device("cpu")
        except Exception:
            pass
    need_std = any(cs is not None for _qm, cs in specs)
    outs = [torch.empty(W3.shape, dtype=orig_dtype, device=out_storage_dev) for _ in range(M)]
    err_mat = torch.empty((M, E), dtype=torch.float64, device=dev)
    norm_vec = torch.empty(E, dtype=torch.float64, device=dev)
    step = _resolve_standin_expert_batch(N, K, expert_batch, dev)
    for e0 in range(0, E, step):
        e1 = min(E, e0 + step)
        Be = e1 - e0
        Wf = W3[e0:e1].to(dev, dtype=torch.float32)
        si = _rht_signs_batched(Be, K, seed + e0 * 31, 31, dev) if use_rot_in else None
        Wr_in = ((Wf * si[:, None, :]).reshape(Be, N, K // b_in, b_in) @ H_in).reshape(Be, N, K) if use_rot_in else Wf
        so = _rht_signs_batched(Be, N, seed + e0 * 31 + 1, 31, dev) if use_rot_out else None
        Wr = (((Wr_in.transpose(-2, -1) * so[:, None, :]).reshape(Be, K, N // b_out, b_out) @ H_out)
              .reshape(Be, K, N).transpose(-2, -1).contiguous()) if use_rot_out else Wr_in
        if use_rot_out:
            Wr_in = None
        norm_vec[e0:e1] = Wf.pow(2).sum(dim=(-2, -1), dtype=torch.float64)
        row_amax = Wr.abs().amax(dim=-1, keepdim=True)
        row_std = Wr.std(dim=-1, unbiased=False, keepdim=True) if need_std else None
        for j, (eff_qmax, clip_sigma) in enumerate(specs):
            scale = _standin_scale_from_stats(row_amax, row_std, float(eff_qmax), clip_sigma)
            Qr = (Wr / scale).round().clamp(-float(eff_qmax), float(eff_qmax)) * scale
            Q_in = (((Qr.transpose(-2, -1).reshape(Be, K, N // b_out, b_out) @ H_out).reshape(Be, K, N) * so[:, None, :])
                    .transpose(-2, -1)) if use_rot_out else Qr
            Q = ((Q_in.reshape(Be, N, K // b_in, b_in) @ H_in).reshape(Be, N, K) * si[:, None, :]) if use_rot_in else Q_in
            err_mat[j, e0:e1] = (Q - Wf).pow(2).sum(dim=(-2, -1), dtype=torch.float64)
            outs[j][e0:e1] = Q.to(out_storage_dev, dtype=orig_dtype)
            del scale, Qr, Q_in, Q
        del Wf, Wr_in, Wr, row_amax, row_std, si, so
    stacked_cpu = torch.cat([norm_vec.unsqueeze(0), err_mat], dim=0).cpu().tolist()
    norm_list = stacked_cpu[0]
    norm_sum = float(sum(norm_list))
    results: list[tuple[torch.Tensor, float, float, list[float]]] = []
    for j in range(M):
        err_list = stacked_cpu[j + 1]
        results.append((
            outs[j],
            float(sum(err_list)),
            norm_sum,
            [round(er / max(nr, 1e-30), 10) for er, nr in zip(err_list, norm_list)],
        ))
    return results


def _rotated_standin_3d(
    W3: torch.Tensor, bits: int = TRUNK_PROBE_BITS, seed: int = 0, *, rot_out: bool = True, expert_batch: int = 32,
    compute_dev: torch.device | None = None, qmax: float | None = None, clip_sigma: float | None = None,
) -> tuple[torch.Tensor, float, float, list[float]]:
    """Batched 3D MoE rotated-basis stand-in quantization with single-sync per-expert error reduction."""
    eff_qmax = float(qmax) if qmax is not None else float((1 << (int(bits) - 1)) - 1)
    return _rotated_standin_3d_multi(
        W3, [(eff_qmax, clip_sigma)], seed=seed, rot_out=rot_out,
        expert_batch=expert_batch, compute_dev=compute_dev,
    )[0]


def _rotated_standin_multi_detail(
    W: torch.Tensor,
    specs: list[tuple[float, float | None]],
    seed: int = 0,
    *,
    rot_out: bool = True,
    chunk_rows: int = 8192,
    expert_batch: int = 32,
    compute_dev: torch.device | None = None,
) -> list[tuple[torch.Tensor, float, float, list[float] | None]]:
    """Fused multi-spec stand-in quantization sharing forward RHT + sign RNG across ``specs``."""
    if W.ndim == 3:
        return [
            (q3, er, nr, pe)
            for q3, er, nr, pe in _rotated_standin_3d_multi(
                W, specs, seed=seed, rot_out=rot_out, expert_batch=expert_batch, compute_dev=compute_dev,
            )
        ]
    if W.ndim == 2:
        return [
            (q2, er, nr, None)
            for q2, er, nr in _rotated_standin_2d_multi(
                W, specs, seed=seed, rot_out=rot_out, chunk_rows=chunk_rows,
            )
        ]
    return [(W.clone(), 0.0, 0.0, None) for _ in specs]


def _rotated_standin_detail(
    W: torch.Tensor, bits: int = TRUNK_PROBE_BITS, seed: int = 0, *, rot_out: bool = True, chunk_rows: int = 8192,
    expert_batch: int = 32, compute_dev: torch.device | None = None,
    qmax: float | None = None, clip_sigma: float | None = None,
) -> tuple[torch.Tensor, float, float, list[float] | None]:
    if W.ndim == 3:
        return _rotated_standin_3d(
            W, bits=bits, seed=seed, rot_out=rot_out, expert_batch=expert_batch,
            compute_dev=compute_dev, qmax=qmax, clip_sigma=clip_sigma,
        )
    if W.ndim == 2:
        q2, err_sq, norm_sq = _rotated_standin_2d(
            W, bits=bits, seed=seed, rot_out=rot_out, chunk_rows=chunk_rows, qmax=qmax, clip_sigma=clip_sigma,
        )
        return q2, err_sq, norm_sq, None
    return W.clone(), 0.0, 0.0, None


def _rotated_standin(W: torch.Tensor, bits: int, seed: int, *, rot_out: bool = True, chunk_rows: int = 8192) -> tuple[torch.Tensor, float]:
    q, err_sq, norm_sq, _ = _rotated_standin_detail(W, bits=bits, seed=seed, rot_out=rot_out, chunk_rows=chunk_rows)
    return q, ((err_sq / norm_sq) if norm_sq > 0.0 else 0.0)


def _rotated_standin_clipped(
    W: torch.Tensor, qmax: float, clip_sigma: float, seed: int, *, rot_out: bool = True,
    chunk_rows: int = 8192, expert_batch: int = 32, compute_dev: torch.device | None = None,
) -> tuple[torch.Tensor, float]:
    """Gaussian-sigma clipped rotated symmetric stand-in returning ``(W_q, realized_rel_mse)``."""
    q, err_sq, norm_sq, _ = _rotated_standin_detail(
        W, bits=TRUNK_PROBE_BITS, seed=seed, rot_out=rot_out, chunk_rows=chunk_rows,
        expert_batch=expert_batch, compute_dev=compute_dev, qmax=float(qmax), clip_sigma=float(clip_sigma),
    )
    return q, ((err_sq / norm_sq) if norm_sq > 0.0 else 0.0)


def _probe_spec_for_unit(role: str, pt: str, probe_pair: str = DEFAULT_PROBE_PAIR) -> tuple[str, float, float]:
    """Resolve ``(spec_name, qmax, clip_sigma)`` for a unit role and 2-point probe tag ``'lo'`` or ``'hi'``."""
    pair = PROBE_PAIRS.get(probe_pair)
    if pair is None:
        raise ValueError(f"unknown probe_pair {probe_pair!r}; expected one of {tuple(PROBE_PAIRS)}")
    if pt == "hi":
        name = pair["high"]
    elif pt == "lo":
        is_mlp_low = str(role).lower() in ("experts", "mlp", "mlp_up", "mlp_down")
        name = pair["low_mlp"] if is_mlp_low else pair["low_attn"]
    else:
        raise ValueError(f"unknown probe tag {pt!r}; expected 'lo' or 'hi'")
    qmax, clip_sigma = PROBE_SPECS[name]
    return name, qmax, clip_sigma


def _sublayer_of_role(role: str) -> str:
    return "mlp" if str(role).lower() in ("experts", "shared", "mlp", "mlp_up", "mlp_down") else "attn"


def _sublayer_of_uid(uid: str, role: str | None = None) -> str:
    if role:
        return _sublayer_of_role(role)
    lo = str(uid).lower()
    return "mlp" if any(tok in lo for tok in (".experts", ".mlp", ".shared", ".gate_proj", ".up_proj", ".down_proj", ".w1", ".w2", ".w3")) else "attn"


def _role_group_of_unit(uid: str, role: str | None = None) -> str:
    """Role-separated 2-point anchor group: ``experts_down`` | ``experts_gate_up`` | ``attn`` | ``mlp``."""
    r = str(role or "").lower()
    u_lo = str(uid).lower()
    if r == "experts" or ".experts." in u_lo:
        return "experts_down" if u_lo.endswith(".down") else "experts_gate_up"
    return _sublayer_of_uid(uid, role)


def _select_anchor_layers(n_layers: int, loop_passes: dict[int, int] | None = None, regimes: list[str] | None = None) -> set[int]:
    """Select anchor layers covering boundaries, loop transitions, regimes, and <= 8-layer max gap."""
    anchors = set(range(n_layers)) if n_layers <= 6 else (set(range(0, n_layers, max(1, (n_layers - 1) // 5))) | {1, n_layers - 1})
    if loop_passes:
        loop_ls = sorted(int(l) for l, p in loop_passes.items() if int(p) > 1)
        if loop_ls:
            for b in (loop_ls[0] - 1, loop_ls[0], loop_ls[-1], loop_ls[-1] + 1):
                if 0 <= b < n_layers:
                    anchors.add(b)
    if regimes:
        by_reg: dict[str, list[int]] = {}
        for li, reg in enumerate(regimes[:n_layers]):
            by_reg.setdefault(reg, []).append(li)
        for idxs in by_reg.values():
            n_reg = len(idxs)
            if n_reg >= 1:
                anchors.update((idxs[0], idxs[-1]))
            if n_reg >= 3 and idxs[0] == 0:
                anchors.add(idxs[1])
            if n_reg >= 4:
                n_want = 3 if n_reg < 6 else (4 if n_reg < 14 else 5)
                if sum(1 for li in idxs if li in anchors) < n_want:
                    anchors.update(idxs[int(round(k * (n_reg - 1) / float(n_want - 1)))] for k in range(1, n_want - 1))
            idx_pos = {li: pos for pos, li in enumerate(idxs)}
            while True:
                reg_anc = [li for li in idxs if li in anchors]
                added = False
                for a, b in zip(reg_anc, reg_anc[1:]):
                    if b - a > 8 and idx_pos[b] - idx_pos[a] > 1:
                        anchors.add(idxs[(idx_pos[a] + idx_pos[b]) // 2])
                        added = True
                if not added:
                    break
    return anchors


def _layer_regimes(n_layers: int, arch: Any, loop_passes: dict[int, int] | None = None) -> list[str]:
    ltypes = getattr(arch, "layer_types", None)
    lp = {int(l): int(p) for l, p in (loop_passes or {}).items() if int(p) > 1}
    ls, le = (min(lp), max(lp) + 1) if lp else (-1, -1)
    return [
        f"{('pre' if l < ls else 'loop' if l < le else 'post') if lp else 'trunk'}:"
        f"{str(ltypes[l]) if (isinstance(ltypes, (list, tuple)) and l < len(ltypes)) else 'full'}"
        for l in range(n_layers)
    ]


def _interp_map_kl_by_regime(anchor_map_kl: dict[int, float], n_layers: int, regimes: list[str] | None = None) -> dict[int, float]:
    """Log-linear interpolation of anchor map KL per ``(loop_regime, layer_type)`` regime."""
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
        lo, hi = max(x for x in xs if x < l), min(x for x in xs if x > l)
        v0, v1, t = float(anchor_map_kl[lo]), float(anchor_map_kl[hi]), (l - lo) / float(hi - lo)
        return math.exp(math.log(v0) + t * (math.log(v1) - math.log(v0))) if (v0 > 0.0 and v1 > 0.0) else (v0 + (v1 - v0) * t)

    return {
        l: max(1e-12, _interp_from(l, (by_reg.get(regimes[l], []) if (regimes and l < len(regimes)) else []) or all_xs))
        for l in range(n_layers)
    }


def _curve_from_probe(kl_probe: float, mse_probe: float | None = None) -> dict[str, float]:
    kl_p = max(0.0, float(kl_probe))
    ref_mse = float(mse_probe) if (mse_probe is not None and mse_probe > 1e-12) else WIDTH_MSE["t5"]
    curve = {w: round(kl_p * (WIDTH_MSE[w] / ref_mse), 10) for w in WIDTH_ORDER}
    run = None
    for w in WIDTH_ORDER:
        run = curve[w] if run is None else min(run, curve[w])
        curve[w] = run
    return curve


def _slope_from_2pt(kl_l: float, ml: float, kl_h: float, mh: float) -> float:
    """Floor-cancelling linear KL/MSE slope from non-negative 2-point ``(low, high)`` measurements.

    Returns ``0.0`` whenever ``dkl <= 1e-15`` or ``dm <= 1e-12`` (noise floor swallowed the slope)
    rather than falling back to ``kl_h / mh``, which would divide the chaos floor by a tiny high-bit MSE.
    """
    dm = ml - mh
    dkl = kl_l - kl_h
    if dm > 1e-12 and dkl > 1e-15:
        return dkl / dm
    return 0.0


def _curve_from_2pt(kl_lo: float, m_lo: float, kl_hi: float, m_hi: float) -> tuple[dict[str, float], float]:
    """Reconstruct strictly convex floor-cancelled KL(w) across WIDTH_ORDER and diagnostic ``gamma``."""
    raw_kl_l, raw_kl_h = float(kl_lo), float(kl_hi)
    ml, mh = float(m_lo), float(m_hi)
    if not (math.isfinite(raw_kl_l) and math.isfinite(raw_kl_h) and math.isfinite(ml) and math.isfinite(mh)):
        raise ValueError(f"non-finite 2-point probe inputs: kl=({kl_lo}, {kl_hi}), mse=({m_lo}, {m_hi})")
    kl_l, kl_h = max(0.0, raw_kl_l), max(0.0, raw_kl_h)
    if mh <= 1e-12 or ml <= mh * 1.01 or kl_h <= 1e-15 or kl_l <= 1.01 * kl_h:
        gamma = GAMMA_DEFAULT
    else:
        raw_gamma = math.log(kl_l / kl_h) / math.log(ml / mh)
        gamma = max(GAMMA_MIN, min(GAMMA_MAX, raw_gamma))
    slope = _slope_from_2pt(kl_l, ml, kl_h, mh)
    curve = {w: round(slope * WIDTH_MSE[w], 10) for w in WIDTH_ORDER}
    run = None
    for w in WIDTH_ORDER:
        run = curve[w] if run is None else min(run, curve[w])
        curve[w] = run
    return curve, float(gamma)


def _median_pos(vals: list[float]) -> float:
    pos = sorted(v for v in vals if v > 0.0 and math.isfinite(v))
    if not pos:
        return 1.0
    m = len(pos) // 2
    return pos[m] if len(pos) % 2 == 1 else 0.5 * (pos[m - 1] + pos[m])


def _sorted_width_keys(keys) -> list[str]:
    return sorted(keys, key=lambda k: (_WIDTH_SORT_ORDER.get(str(k), 99.0), str(k)))


def _combine_domain_curves(
    domain_curves: dict[str, dict[str, dict[str, float]]], all_uids: list[str], *, max_weight: float = 0.3,
) -> dict[str, dict[str, float]]:
    """Combine median-normalized per-domain curves via ``max_weight*max + (1-max_weight)*mean``."""
    if not (0.0 <= max_weight <= 1.0):
        raise ValueError(f"max_weight must be in [0, 1], got {max_weight}")
    doms = sorted(domain_curves.keys())
    if not doms:
        return {}
    if len(doms) == 1:
        return {
            uid: {w: domain_curves[doms[0]][uid][w] for w in _sorted_width_keys(domain_curves[doms[0]][uid])}
            for uid in all_uids if uid in domain_curves[doms[0]]
        }
    dom_scales = {
        d: _median_pos([float(c.get("4", c.get("t6", 0.0))) for uid, c in domain_curves[d].items() if uid != "head"])
        for d in doms
    }
    global_scale = _median_pos(list(dom_scales.values()))
    combined: dict[str, dict[str, float]] = {}
    for uid in all_uids:
        present = [d for d in doms if uid in domain_curves[d]]
        if not present:
            continue
        w_keys = _sorted_width_keys(domain_curves[present[0]][uid].keys())
        curve: dict[str, float] = {}
        for w in w_keys:
            norm_vals = [float(domain_curves[d][uid][w]) / max(dom_scales[d], 1e-12) for d in present if w in domain_curves[d][uid]]
            mean_v = sum(norm_vals) / float(max(1, len(norm_vals)))
            max_v = max(norm_vals) if norm_vals else 0.0
            curve[w] = round((max_weight * max_v + (1.0 - max_weight) * mean_v) * global_scale, 10)
        run = None
        for w in w_keys:
            run = curve[w] if run is None else min(run, curve[w])
            curve[w] = run
        combined[uid] = curve
    return combined


def _resolve_probe_kls_for_domain(
    *, units_meta: list[dict], n_layers: int, layer_regimes: list[str] | None,
    d_iso: dict[str, list[float]], d_l_iso: dict[int, float], d_map_kl: dict[int, float],
    d_sub_raw: dict[str, dict[int, float]], d_direct_raw: dict[str, float],
    group_names: tuple[str, ...], group_fn, default_mse: float,
    grp_share_override: dict[str, float] | None = None,
    layer_ratio_override: dict[str, float] | None = None,
) -> tuple[dict[str, tuple[float, float]], dict[int, float]]:
    """Resolve ``{uid: (kl_probe, rel_mse)}`` and layer gains for one domain and one probe width."""
    interp_kl = _interp_map_kl_by_regime(d_map_kl, n_layers, regimes=layer_regimes)
    interp_sub_kl = {
        grp: _interp_map_kl_by_regime(d_sub_raw[grp], n_layers, regimes=layer_regimes)
        for grp in group_names if d_sub_raw.get(grp)
    }
    lg = {
        l: max((interp_kl[l] / float(d_l_iso.get(l, 0.0))) if float(d_l_iso.get(l, 0.0)) > 1e-18 else interp_kl[l], 1e-9)
        for l in range(n_layers)
    }
    grp_iso_sum: dict[tuple[int, str], float] = {}
    grp_unit_cnt: dict[tuple[int, str], int] = {}
    for um in units_meta:
        key = (int(um["layer"]), group_fn(um["uid"], um.get("role")))
        grp_iso_sum[key] = grp_iso_sum.get(key, 0.0) + max(0.0, float((d_iso.get(um["uid"]) or [0.0])[0]))
        grp_unit_cnt[key] = grp_unit_cnt.get(key, 0) + 1

    d_direct = {k: max(0.0, float(v)) for k, v in d_direct_raw.items()}
    if d_direct:
        dir_groups: dict[tuple[int, str | None], list[str]] = {}
        for um in units_meta:
            uid = um["uid"]
            if uid not in d_direct:
                continue
            l, grp = int(um["layer"]), group_fn(uid, um.get("role"))
            if (d_sub_raw.get(grp) or {}).get(l) is not None:
                dir_groups.setdefault((l, grp), []).append(uid)
            elif d_map_kl.get(l) is not None:
                dir_groups.setdefault((l, None), []).append(uid)
        for (l, grp), grp_uids in dir_groups.items():
            ref_kl = float(d_sub_raw[grp][l]) if grp is not None else float(d_map_kl[l])
            sum_dir = sum(d_direct[u] for u in grp_uids)
            if ref_kl > 0.0 and sum_dir > ref_kl:
                sc = ref_kl / sum_dir
                for u in grp_uids:
                    d_direct[u] *= sc

    out: dict[str, tuple[float, float]] = {}
    for um in units_meta:
        uid, layer = um["uid"], int(um["layer"])
        grp = group_fn(uid, um.get("role"))
        iso_sq, rel_mse = d_iso.get(uid, [0.0, default_mse])
        if uid in d_direct:
            kl_probe = float(d_direct[uid])
        elif grp in interp_sub_kl:
            if grp_share_override is not None and uid in grp_share_override:
                kl_probe = float(interp_sub_kl[grp][layer]) * float(grp_share_override[uid])
            elif grp_unit_cnt.get((layer, grp), 0) == 1:
                kl_probe = float(interp_sub_kl[grp][layer])
            elif grp_iso_sum.get((layer, grp), 0.0) > 1e-18:
                kl_probe = float(interp_sub_kl[grp][layer]) * (max(0.0, float(iso_sq)) / grp_iso_sum[(layer, grp)])
            else:
                kl_probe = lg.get(layer, 1.0) * float(iso_sq)
        elif layer_ratio_override is not None and uid in layer_ratio_override:
            kl_probe = float(interp_kl[layer]) * float(layer_ratio_override[uid])
        else:
            kl_probe = lg.get(layer, 1.0) * float(iso_sq)
        out[uid] = (kl_probe, float(rel_mse))
    return out, lg


def _consistent_2pt_shares(
    units_meta: list[dict],
    d_iso_lo: dict[str, list[float]],
    d_iso_hi: dict[str, list[float]],
    d_l_iso_lo: dict[int, float],
    d_l_iso_hi: dict[int, float],
    group_fn,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute a single consistent per-unit share applied to BOTH low and high 2-point probe KLs.

    Using ``iso_lo / grp_iso_sum_lo`` (falling back to ``iso_hi / grp_iso_sum_hi`` when ``lo`` sum <= 1e-18)
    guarantees that whenever ``sub_kl_lo > sub_kl_hi``, every positive-share unit in that group has
    ``kl_lo > kl_hi``, preventing sub-linear ``iso_sq`` drift from inverting 2-point slopes.
    """
    grp_sum_lo: dict[tuple[int, str], float] = {}
    grp_sum_hi: dict[tuple[int, str], float] = {}
    grp_cnt: dict[tuple[int, str], int] = {}
    for um in units_meta:
        uid, layer = um["uid"], int(um["layer"])
        key = (layer, group_fn(uid, um.get("role")))
        grp_sum_lo[key] = grp_sum_lo.get(key, 0.0) + max(0.0, float((d_iso_lo.get(uid) or [0.0])[0]))
        grp_sum_hi[key] = grp_sum_hi.get(key, 0.0) + max(0.0, float((d_iso_hi.get(uid) or [0.0])[0]))
        grp_cnt[key] = grp_cnt.get(key, 0) + 1

    grp_share: dict[str, float] = {}
    layer_ratio: dict[str, float] = {}
    for um in units_meta:
        uid, layer = um["uid"], int(um["layer"])
        key = (layer, group_fn(uid, um.get("role")))
        iso_lo = max(0.0, float((d_iso_lo.get(uid) or [0.0])[0]))
        iso_hi = max(0.0, float((d_iso_hi.get(uid) or [0.0])[0]))
        if grp_cnt.get(key, 0) == 1:
            grp_share[uid] = 1.0
        elif grp_sum_lo.get(key, 0.0) > 1e-18:
            grp_share[uid] = iso_lo / grp_sum_lo[key]
        elif grp_sum_hi.get(key, 0.0) > 1e-18:
            grp_share[uid] = iso_hi / grp_sum_hi[key]

        l_lo = float(d_l_iso_lo.get(layer, 0.0))
        l_hi = float(d_l_iso_hi.get(layer, 0.0))
        if l_lo > 1e-18:
            layer_ratio[uid] = iso_lo / l_lo
        elif l_hi > 1e-18:
            layer_ratio[uid] = iso_hi / l_hi
    return grp_share, layer_ratio


def _finalize_optional_sections(
    doc: dict[str, Any], *, domains: list[str], domain_curves: dict, rows: int,
    route_counts: dict | None, route_rows: int | None, expert_errors: dict | None, routed_energy: dict | None,
    kl_mask_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if len(domains) > 1:
        doc["domain_units"] = domain_curves
    if route_counts:
        doc["route_counts"] = route_counts
        doc["route_rows"] = int(route_rows if route_rows is not None else rows)
    if expert_errors:
        doc["expert_errors"] = dict(sorted(expert_errors.items()))
    if routed_energy:
        clean_re = {
            sec: {dom: {str(k): lm[k] for k in sorted(lm, key=lambda x: int(x))}
                  for dom in sorted(sec_m) if isinstance((lm := sec_m.get(dom)), dict) and lm}
            for sec in ("gate_up", "down", "counts") if isinstance((sec_m := routed_energy.get(sec)), dict)
        }
        clean_re = {sec: v for sec, v in clean_re.items() if v}
        if clean_re:
            doc["routed_energy"] = clean_re
    if kl_mask_summary is not None:
        doc["kl_mask_summary"] = kl_mask_summary
    return doc


def _assemble_sensitivity_doc(
    *, model_path: str, rows: int, seq_len: int, seed: int, n_layers: int, domains: list[str],
    units_meta: list[dict], unit_iso_sq_by_domain: dict[str, dict[str, list[float]]],
    layer_iso_sq_by_domain: dict[str, dict[int, float]], layer_map_kl_by_domain: dict[str, dict[int, float]],
    direct_unit_kl_by_domain: dict[str, dict[str, float]], layer_regimes: list[str] | None,
    head_curve_by_domain: dict[str, dict[str, float]] | None, route_counts: dict[str, dict[str, list[int]]] | None,
    expert_errors: dict[str, list[float]] | None,
    sublayer_map_kl_by_domain: dict[str, dict[str, dict[int, float]]] | None = None,
    route_rows: int | None = None, routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] | None = None,
    kl_mask_summary: dict[str, Any] | None = None,
    sensitivity_format: str = "fitq-sensitivity/1",
) -> dict:
    """Assemble legacy 1-point ``fitq-sensitivity/1`` document from anchor maps, iso^2, and direct L0/L1 KL."""
    domain_curves: dict[str, dict[str, dict[str, float]]] = {}
    layer_gains_by_domain: dict[str, dict[int, float]] = {}
    all_uids = [u["uid"] for u in units_meta] + (["head"] if head_curve_by_domain else [])
    has_sublayer_maps = bool(sublayer_map_kl_by_domain and any(
        bool((sublayer_map_kl_by_domain.get(d) or {}).get(sb)) for d in domains for sb in ("attn", "mlp")))

    for d in domains:
        resolved, lg = _resolve_probe_kls_for_domain(
            units_meta=units_meta, n_layers=n_layers, layer_regimes=layer_regimes,
            d_iso=unit_iso_sq_by_domain.get(d, {}), d_l_iso=layer_iso_sq_by_domain.get(d, {}),
            d_map_kl=layer_map_kl_by_domain.get(d, {}),
            d_sub_raw=(sublayer_map_kl_by_domain.get(d) or {}) if sublayer_map_kl_by_domain else {},
            d_direct_raw=direct_unit_kl_by_domain.get(d, {}),
            group_names=("attn", "mlp"), group_fn=_sublayer_of_uid, default_mse=WIDTH_MSE["t5"],
        )
        layer_gains_by_domain[d] = lg
        dc = {um["uid"]: _curve_from_probe(*resolved[um["uid"]]) for um in units_meta}
        if head_curve_by_domain and d in head_curve_by_domain:
            dc["head"] = {w: head_curve_by_domain[d][w] for w in _sorted_width_keys(head_curve_by_domain[d])}
        domain_curves[d] = dc

    doc: dict[str, Any] = {
        "format": sensitivity_format, "model": str(model_path),
        "method": "rotated_standin_kl_fp32_submapinterp" if has_sublayer_maps else "rotated_standin_kl_fp32_mapinterp",
        "probe_bits": TRUNK_PROBE_BITS, "rows": int(rows), "seq_len": int(seq_len), "seed": int(seed),
        "domains": list(domains),
        "layer_gains": {str(l): round(sum(layer_gains_by_domain[d].get(l, 1.0) for d in domains) / float(max(1, len(domains))), 10)
                        for l in range(n_layers)},
        "units": _combine_domain_curves(domain_curves, all_uids),
    }
    return _finalize_optional_sections(
        doc, domains=domains, domain_curves=domain_curves, rows=rows,
        route_counts=route_counts, route_rows=route_rows, expert_errors=expert_errors, routed_energy=routed_energy,
        kl_mask_summary=kl_mask_summary,
    )


def _assemble_sensitivity_doc_2pt(
    *, model_path: str, rows: int, seq_len: int, seed: int, n_layers: int, domains: list[str],
    units_meta: list[dict], probes: dict[str, dict[str, Any]], probe_pair: str,
    layer_regimes: list[str] | None, head_curve_by_domain: dict[str, dict[str, float]] | None,
    route_counts: dict[str, dict[str, list[int]]] | None, expert_errors: dict[str, list[float]] | None,
    route_rows: int | None = None, routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] | None = None,
    kl_mask_summary: dict[str, Any] | None = None,
    sensitivity_format: str = "fitq-sensitivity/1",
) -> dict:
    """Assemble floor-cancelling 2-point FP32 ``fitq-sensitivity/1`` document with role-separated anchor streams."""
    domain_curves: dict[str, dict[str, dict[str, float]]] = {}
    layer_gains_by_domain: dict[str, dict[int, float]] = {}
    gamma_accum: dict[str, list[float]] = {u["uid"]: [] for u in units_meta}
    chaos_floor_accum: dict[str, list[float]] = {u["uid"]: [] for u in units_meta}
    all_uids = [u["uid"] for u in units_meta] + (["head"] if head_curve_by_domain else [])

    for d in domains:
        d_iso_lo = probes["lo"]["unit_iso_sq_by_domain"].get(d, {})
        d_iso_hi = probes["hi"]["unit_iso_sq_by_domain"].get(d, {})
        d_l_iso_lo = probes["lo"]["layer_iso_sq_by_domain"].get(d, {})
        d_l_iso_hi = probes["hi"]["layer_iso_sq_by_domain"].get(d, {})
        grp_share, layer_ratio = _consistent_2pt_shares(
            units_meta, d_iso_lo, d_iso_hi, d_l_iso_lo, d_l_iso_hi, _role_group_of_unit,
        )
        res_lo, _ = _resolve_probe_kls_for_domain(
            units_meta=units_meta, n_layers=n_layers, layer_regimes=layer_regimes,
            d_iso=d_iso_lo, d_l_iso=d_l_iso_lo,
            d_map_kl=probes["lo"]["layer_map_kl_by_domain"].get(d, {}),
            d_sub_raw=probes["lo"]["sublayer_map_kl_by_domain"].get(d, {}),
            d_direct_raw=probes["lo"]["direct_unit_kl_by_domain"].get(d, {}),
            group_names=ROLE_GROUPS_2PT, group_fn=_role_group_of_unit, default_mse=WIDTH_MSE["2.5"],
            grp_share_override=grp_share, layer_ratio_override=layer_ratio,
        )
        res_hi, lg_hi = _resolve_probe_kls_for_domain(
            units_meta=units_meta, n_layers=n_layers, layer_regimes=layer_regimes,
            d_iso=d_iso_hi, d_l_iso=d_l_iso_hi,
            d_map_kl=probes["hi"]["layer_map_kl_by_domain"].get(d, {}),
            d_sub_raw=probes["hi"]["sublayer_map_kl_by_domain"].get(d, {}),
            d_direct_raw=probes["hi"]["direct_unit_kl_by_domain"].get(d, {}),
            group_names=ROLE_GROUPS_2PT, group_fn=_role_group_of_unit, default_mse=WIDTH_MSE["t5"],
            grp_share_override=grp_share, layer_ratio_override=layer_ratio,
        )
        layer_gains_by_domain[d] = lg_hi
        dc: dict[str, dict[str, float]] = {}
        for um in units_meta:
            uid = um["uid"]
            kl_lo, m_lo = res_lo[uid]
            kl_hi, m_hi = res_hi[uid]
            curve, gamma = _curve_from_2pt(kl_lo, m_lo, kl_hi, m_hi)
            kl_l_cl, kl_h_cl = max(0.0, float(kl_lo)), max(0.0, float(kl_hi))
            slope = _slope_from_2pt(kl_l_cl, float(m_lo), kl_h_cl, float(m_hi))
            dc[uid] = curve
            gamma_accum[uid].append(gamma)
            chaos_floor_accum[uid].append(max(0.0, kl_h_cl - slope * float(m_hi)))
        if head_curve_by_domain and d in head_curve_by_domain:
            dc["head"] = {w: head_curve_by_domain[d][w] for w in _sorted_width_keys(head_curve_by_domain[d])}
        domain_curves[d] = dc

    doc: dict[str, Any] = {
        "format": sensitivity_format, "model": str(model_path),
        "method": "rotated_standin_2pt_fp32_submapinterp",
        "activation_route": "fp32", "sensitivity_mode": "2pt-fp32",
        "probe_pair": str(probe_pair), "probe_points": dict(PROBE_PAIRS[probe_pair]),
        "gamma_by_unit": {uid: round(sum(gs) / float(len(gs)), 6) for uid, gs in sorted(gamma_accum.items()) if gs},
        "chaos_floor_by_unit": {
            uid: round(sum(fs) / float(len(fs)), 10) for uid, fs in sorted(chaos_floor_accum.items()) if fs
        },
        "rows": int(rows), "seq_len": int(seq_len), "seed": int(seed),
        "domains": list(domains),
        "layer_gains": {str(l): round(sum(layer_gains_by_domain[d].get(l, 1.0) for d in domains) / float(max(1, len(domains))), 10)
                        for l in range(n_layers)},
        "units": _combine_domain_curves(domain_curves, all_uids),
    }
    return _finalize_optional_sections(
        doc, domains=domains, domain_curves=domain_curves, rows=rows,
        route_counts=route_counts, route_rows=route_rows, expert_errors=expert_errors, routed_energy=routed_energy,
        kl_mask_summary=kl_mask_summary,
    )


# ---------------------------------------------------------------------------------------------------- adaptive routing convergence
def _average_ranks(vals: list[float]) -> list[float]:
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
    n = len(a)
    if n != len(b) or n < 2:
        return 1.0
    ra, rb = _average_ranks([float(x) for x in a]), _average_ranks([float(x) for x in b])
    ma, mb = sum(ra) / float(n), sum(rb) / float(n)
    da, db = [x - ma for x in ra], [x - mb for x in rb]
    na, nb = math.sqrt(sum(x * x for x in da)), math.sqrt(sum(x * x for x in db))
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0 if (na <= 1e-12 and nb <= 1e-12) else 0.0
    return max(-1.0, min(1.0, float(sum(x * y for x, y in zip(da, db)) / (na * nb))))


def _routing_tail_under_hits_median(
    route_counts: dict[str, dict[Any, list[int | float]]], n_experts: int, *, min_hits: int = ADAPTIVE_ROUTE_MIN_HITS,
) -> float:
    if n_experts <= 0 or not route_counts:
        return 1.0
    layers = {lk for by_l in route_counts.values() if isinstance(by_l, dict) for lk in by_l}
    if not layers:
        return 1.0
    fracs: list[float] = []
    for lk in sorted(layers, key=lambda x: int(x)):
        cells = under = 0
        for by_l in route_counts.values():
            vec = by_l.get(lk) if isinstance(by_l, dict) else None
            if vec is not None and len(vec) >= n_experts:
                cells += n_experts
                under += sum(1 for c in vec[:n_experts] if float(c) < float(min_hits))
        if cells > 0:
            fracs.append(float(under) / float(cells))
    if not fracs:
        return 1.0
    fracs.sort()
    m = len(fracs) // 2
    return fracs[m] if len(fracs) % 2 == 1 else 0.5 * (fracs[m - 1] + fracs[m])


def _routing_usage_weights_by_layer(route_counts: dict[str, dict[Any, list[int | float]]], n_experts: int) -> dict[int, list[float]]:
    if n_experts <= 0 or not route_counts:
        return {}
    from fitq.budget import automap

    rc_int: dict[str, dict[int, list[float]]] = {}
    layers: set[int] = set()
    for dom, by_l in route_counts.items():
        if not isinstance(by_l, dict):
            continue
        d_map = {int(lk): [float(x) for x in vec] for lk, vec in by_l.items()
                 if isinstance(vec, list) and len(vec) == n_experts}
        if d_map:
            rc_int[str(dom)] = d_map
            layers.update(d_map)
    out: dict[int, list[float]] = {}
    for li in sorted(layers):
        res = automap._compute_per_expert_usage_and_shares(li, n_experts, rc_int)
        if res is not None:
            out[li] = res[0]
    return out


class _AdaptiveRoutingStopper:
    """Convergence checker for adaptive streaming MoE routing coverage (tail hits + Spearman stability)."""

    def __init__(
        self, n_experts: int, *, min_hits: int = ADAPTIVE_ROUTE_MIN_HITS,
        tail_frac_target: float = ADAPTIVE_ROUTE_TAIL_FRAC, spearman_target: float = ADAPTIVE_ROUTE_SPEARMAN_TARGET,
        dead_expert_spearman_target: float = ADAPTIVE_ROUTE_DEAD_EXPERT_SPEARMAN,
        dead_expert_consecutive: int = ADAPTIVE_ROUTE_DEAD_EXPERT_CONSECUTIVE,
    ):
        self.n_experts, self.min_hits = int(n_experts), int(min_hits)
        self.tail_frac_target, self.spearman_target = float(tail_frac_target), float(spearman_target)
        self.dead_expert_spearman_target = float(dead_expert_spearman_target)
        self.dead_expert_consecutive = max(1, int(dead_expert_consecutive))
        self.batches_seen = self.high_stab_streak = 0
        self.prev_weights: dict[int, list[float]] | None = None
        self.last_tail_frac, self.last_mean_spearman, self.stop_reason = 1.0, None, None

    def update(self, route_counts: dict[str, dict[Any, list[int | float]]]) -> tuple[bool, dict[str, Any]]:
        self.batches_seen += 1
        tail_frac = _routing_tail_under_hits_median(route_counts, self.n_experts, min_hits=self.min_hits)
        cur_weights = _routing_usage_weights_by_layer(route_counts, self.n_experts)
        mean_spearman: float | None = None
        if self.prev_weights is not None and cur_weights:
            common = sorted(set(self.prev_weights) & set(cur_weights))
            if common:
                mean_spearman = sum(_spearman_rank_corr(self.prev_weights[li], cur_weights[li]) for li in common) / float(len(common))
        self.prev_weights, self.last_tail_frac, self.last_mean_spearman = cur_weights, tail_frac, mean_spearman
        self.high_stab_streak = (self.high_stab_streak + 1
                                 if (mean_spearman is not None and mean_spearman >= self.dead_expert_spearman_target) else 0)
        tail_ok = tail_frac <= self.tail_frac_target + 1e-12
        rank_ok = self.batches_seen < 2 or (mean_spearman is not None and mean_spearman >= self.spearman_target - 1e-12)
        if tail_ok and rank_ok:
            should_stop, reason = True, "converged"
        elif self.high_stab_streak >= self.dead_expert_consecutive:
            should_stop, reason = True, "ranking_stabilized_dead_experts"
        else:
            should_stop, reason = False, None
        self.stop_reason = reason
        return should_stop, {
            "batches_seen": self.batches_seen, "tail_under_min_frac": tail_frac,
            "mean_spearman": mean_spearman, "high_stab_streak": self.high_stab_streak, "reason": reason,
        }


# ---------------------------------------------------------------------------------------------------- sharding & assembly
def _assign_shard_work(
    n_layers: int, units: list[Any], anchor_layers: set[int], direct_layers: set[int],
    shard_idx: int, num_shards: int, *, schedule: list[tuple[int, int]] | None = None,
    return_head_shard: bool = False, is_2pt: bool = True,
):
    """Balance layer isolation, stream-weighted LPT anchor propagation, singleton-deduped LPT direct checks, and lm_head."""
    my_layers = [l for l in range(n_layers) if (l % num_shards) == shard_idx]
    if schedule:
        n_apps, first_app = len(schedule), {}
        for ai, (li, _p) in enumerate(schedule):
            first_app.setdefault(li, ai)
    else:
        n_apps, first_app = max(1, int(n_layers)), {l: l for l in range(n_layers)}

    by_l: dict[int, list[Any]] = {}
    for u in units:
        by_l.setdefault(u.layer, []).append(u)

    grp_fn = (lambda u: _role_group_of_unit(u.uid, u.role)) if is_2pt else (lambda u: _sublayer_of_role(u.role))
    grps_by_l: dict[int, dict[str, list[Any]]] = {}
    for l, us in by_l.items():
        gm: dict[str, list[Any]] = {}
        for u in us:
            gm.setdefault(grp_fn(u), []).append(u)
        grps_by_l[l] = gm

    anc_loads, anc_counts = [0] * num_shards, [0] * num_shards
    anc_by_shard: list[set[int]] = [set() for _ in range(num_shards)]
    anc_owner: dict[int, int] = {}

    def _anc_cost(l: int) -> int:
        n_grps = len(grps_by_l.get(l, {}))
        n_streams = 1 + (n_grps if n_grps >= 2 else 0)
        return n_streams * max(1, n_apps - first_app.get(l, l))

    for l in sorted(anchor_layers, key=lambda l: (-_anc_cost(l), l)):
        dst = min(range(num_shards), key=lambda s: (anc_loads[s], anc_counts[s], s))
        anc_by_shard[dst].add(l)
        anc_owner[l] = dst
        anc_loads[dst] += _anc_cost(l)
        anc_counts[dst] += 1

    total_loads, my_direct = list(anc_loads), set()
    direct_items: list[tuple[int, int, str, int | None]] = []
    for l in sorted(direct_layers):
        gm = grps_by_l.get(l, {})
        has_submap = l in anchor_layers and len(gm) >= 2
        single_uids = {us[0].uid for us in gm.values() if len(us) == 1} if has_submap else set()
        rem_apps = max(1, n_apps - first_app.get(l, l))
        for u in by_l.get(l, []):
            coloc = anc_owner[l] if u.uid in single_uids else None
            direct_items.append((rem_apps, l, u.uid, coloc))
    # Co-locate singleton direct units with their anchor shard (0 extra stream propagation), then LPT-balance the rest.
    for rem_apps, l, uid, coloc in direct_items:
        if coloc is not None:
            if coloc == shard_idx:
                my_direct.add(uid)
    for rem_apps, l, uid, coloc in sorted(
        (it for it in direct_items if it[3] is None),
        key=lambda it: (-it[0], it[1], it[2]),
    ):
        dst = min(range(num_shards), key=lambda s: (total_loads[s], s))
        total_loads[dst] += rem_apps
        if dst == shard_idx:
            my_direct.add(uid)
    if return_head_shard:
        return my_layers, anc_by_shard[shard_idx], my_direct, min(range(num_shards), key=lambda s: (total_loads[s], s))
    return my_layers, anc_by_shard[shard_idx], my_direct


def _write_sensitivity_json(out_dir: Path | str, doc: dict, filename: str = "sensitivity.json") -> dict:
    from fitq.convert.runtime.atomic import atomic_write_json

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dst = out_path / filename
    atomic_write_json(dst, doc, indent=2, sort_keys=True, trailing_newline=True)
    return {"path": str(dst), "document": doc}


def _empty_probe_state(domains: list[str], group_names: tuple[str, ...]) -> dict[str, Any]:
    return {
        "unit_iso_sq_by_domain": {d: {} for d in domains},
        "layer_iso_sq_by_domain": {d: {} for d in domains},
        "layer_map_kl_by_domain": {d: {} for d in domains},
        "sublayer_map_kl_by_domain": {d: {g: {} for g in group_names} for d in domains},
        "direct_unit_kl_by_domain": {d: {} for d in domains},
    }


def _serialize_probe_state(ps: dict[str, Any]) -> dict[str, Any]:
    return {
        "unit_iso_sq_by_domain": ps["unit_iso_sq_by_domain"],
        "layer_iso_sq_by_domain": {d: {str(k): v for k, v in sorted(m.items())} for d, m in ps["layer_iso_sq_by_domain"].items()},
        "layer_map_kl_by_domain": {d: {str(k): v for k, v in sorted(m.items())} for d, m in ps["layer_map_kl_by_domain"].items()},
        "sublayer_map_kl_by_domain": {
            d: {g: {str(k): v for k, v in sorted(m.items())} for g, m in sm.items()}
            for d, sm in ps["sublayer_map_kl_by_domain"].items()
        },
        "direct_unit_kl_by_domain": ps["direct_unit_kl_by_domain"],
    }


def _merge_probe_state(dst: dict[str, Any], src: dict[str, Any], domains: list[str], group_names: tuple[str, ...]) -> None:
    for d in domains:
        dst["unit_iso_sq_by_domain"][d].update((src.get("unit_iso_sq_by_domain") or {}).get(d, {}))
        dst["layer_iso_sq_by_domain"][d].update({int(lk): float(iv) for lk, iv in ((src.get("layer_iso_sq_by_domain") or {}).get(d) or {}).items()})
        dst["layer_map_kl_by_domain"][d].update({int(lk): float(kv) for lk, kv in ((src.get("layer_map_kl_by_domain") or {}).get(d) or {}).items()})
        for g in group_names:
            dst["sublayer_map_kl_by_domain"][d][g].update(
                {int(lk): float(kv) for lk, kv in (((src.get("sublayer_map_kl_by_domain") or {}).get(d) or {}).get(g) or {}).items()}
            )
        dst["direct_unit_kl_by_domain"][d].update((src.get("direct_unit_kl_by_domain") or {}).get(d, {}))


def merge_shards(shard_inputs: list[Path | str], out_dir: Path | str) -> dict:
    """Deterministically merge ``N`` shard files/dirs from ``--shard I/N`` into ``out_dir/sensitivity.json``."""
    from fitq.convert.runner import check_cold_expert_coverage as _check_cold_expert_coverage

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
    if sorted(int(s["shard"]) for s in shards) != list(range(num_shards)):
        raise AutoSensitivityError(f"--merge: expected shard indices 0..{num_shards - 1}, got {sorted(int(s['shard']) for s in shards)}")
    ref = shards[0]
    sens_mode = str(ref.get("sensitivity_mode") or "1pt-legacy")
    probe_pair = str(ref.get("probe_pair") or DEFAULT_PROBE_PAIR)
    for s in shards[1:]:
        for k in ("model", "rows", "seq_len", "seed", "n_layers", "domains"):
            if s.get(k) != ref.get(k):
                raise AutoSensitivityError(f"--merge: shard mismatch on {k!r}: {s.get(k)!r} != {ref.get(k)!r}")
        if str(s.get("sensitivity_mode") or "1pt-legacy") != sens_mode:
            raise AutoSensitivityError(f"--merge: shard mismatch on 'sensitivity_mode': {s.get('sensitivity_mode')!r} != {sens_mode!r}")
        if sens_mode == "2pt-fp32" and str(s.get("probe_pair") or DEFAULT_PROBE_PAIR) != probe_pair:
            raise AutoSensitivityError(f"--merge: shard mismatch on 'probe_pair': {s.get('probe_pair')!r} != {probe_pair!r}")
        if "route_rows" in ref and "route_rows" in s and s.get("route_rows") != ref.get("route_rows"):
            raise AutoSensitivityError(f"--merge: shard mismatch on 'route_rows': {s.get('route_rows')!r} != {ref.get('route_rows')!r}")
        if s.get("kl_mask_sha256") != ref.get("kl_mask_sha256"):
            raise AutoSensitivityError(
                f"--merge: shard mismatch on 'kl_mask_sha256': {s.get('kl_mask_sha256')!r} != {ref.get('kl_mask_sha256')!r}"
            )
        if s.get("kl_mask_summary") != ref.get("kl_mask_summary"):
            raise AutoSensitivityError(
                f"--merge: shard mismatch on 'kl_mask_summary': {s.get('kl_mask_summary')!r} != {ref.get('kl_mask_summary')!r}"
            )

    domains = list(ref["domains"])
    head_curve = route_counts = None
    expert_errors: dict[str, list[float]] = {}
    routed_energy: dict[str, dict[str, dict[str, list[float | int]]]] = {sec: {d: {} for d in domains} for sec in ("gate_up", "down", "counts")}
    probes_merged = (
        {pt: _empty_probe_state(domains, ROLE_GROUPS_2PT) for pt in ("lo", "hi")}
        if sens_mode == "2pt-fp32"
        else {"legacy": _empty_probe_state(domains, ("attn", "mlp"))}
    )
    for s in sorted(shards, key=lambda d: int(d["shard"])):
        if sens_mode == "2pt-fp32":
            s_probes = s.get("probes") or {}
            for pt in ("lo", "hi"):
                _merge_probe_state(probes_merged[pt], s_probes.get(pt) or {}, domains, ROLE_GROUPS_2PT)
        else:
            _merge_probe_state(probes_merged["legacy"], s, domains, ("attn", "mlp"))
        head_curve = s["head_curve_by_domain"] if s.get("head_curve_by_domain") else head_curve
        route_counts = s["route_counts"] if (s.get("route_counts") and route_counts is None) else route_counts
        expert_errors.update(s.get("expert_errors") or {})
        if isinstance(s.get("routed_energy"), dict):
            for sec in ("gate_up", "down", "counts"):
                for d in domains:
                    routed_energy[sec][d].update({str(lk): vec for lk, vec in ((s["routed_energy"].get(sec) or {}).get(d) or {}).items()})
    if route_counts:
        _check_cold_expert_coverage(route_counts, n_layers=int(ref["n_layers"]))
    has_re = any(bool(routed_energy[sec][d]) for sec in ("gate_up", "down") for d in domains)
    if sens_mode == "2pt-fp32":
        return _write_sensitivity_json(out_dir, _assemble_sensitivity_doc_2pt(
            model_path=ref["model"], rows=int(ref["rows"]), seq_len=int(ref["seq_len"]), seed=int(ref["seed"]),
            n_layers=int(ref["n_layers"]), domains=domains, units_meta=ref["units_meta"],
            probes=probes_merged, probe_pair=probe_pair, layer_regimes=ref.get("layer_regimes"),
            head_curve_by_domain=head_curve, route_counts=route_counts,
            expert_errors=expert_errors or None, route_rows=ref.get("route_rows"),
            routed_energy=routed_energy if has_re else None,
            kl_mask_summary=ref.get("kl_mask_summary"),
        ))
    ps = probes_merged["legacy"]
    has_sub = any(bool(ps["sublayer_map_kl_by_domain"][d][sb]) for d in domains for sb in ("attn", "mlp"))
    return _write_sensitivity_json(out_dir, _assemble_sensitivity_doc(
        model_path=ref["model"], rows=int(ref["rows"]), seq_len=int(ref["seq_len"]), seed=int(ref["seed"]),
        n_layers=int(ref["n_layers"]), domains=domains, units_meta=ref["units_meta"],
        unit_iso_sq_by_domain=ps["unit_iso_sq_by_domain"], layer_iso_sq_by_domain=ps["layer_iso_sq_by_domain"],
        layer_map_kl_by_domain=ps["layer_map_kl_by_domain"], direct_unit_kl_by_domain=ps["direct_unit_kl_by_domain"],
        layer_regimes=ref.get("layer_regimes"), head_curve_by_domain=head_curve, route_counts=route_counts,
        expert_errors=expert_errors or None, sublayer_map_kl_by_domain=ps["sublayer_map_kl_by_domain"] if has_sub else None,
        route_rows=ref.get("route_rows"), routed_energy=routed_energy if has_re else None,
        kl_mask_summary=ref.get("kl_mask_summary"),
    ))


def _order_probe_units(
    units_to_probe: list[Any], matched_by_uid: dict[str, list[torch.nn.Parameter]],
    need_iso: bool, need_whole: bool, allow_keep_last: bool = True,
) -> tuple[list[Any], bool]:
    """Place the largest disjoint unit last when a whole-layer probe follows so it stays quantized in-place."""
    if not (allow_keep_last and need_iso and need_whole and units_to_probe):
        return list(units_to_probe), False
    seen: set[int] = set()
    for u in units_to_probe:
        for p in matched_by_uid[u.uid]:
            if id(p) in seen:
                return list(units_to_probe), False
            seen.add(id(p))
    best_i = max(range(len(units_to_probe)),
                 key=lambda i: sum(int(p.numel()) * int(p.element_size()) for p in matched_by_uid[units_to_probe[i].uid]))
    return [u for i, u in enumerate(units_to_probe) if i != best_i] + [units_to_probe[best_i]], True


# ---------------------------------------------------------------------------------------------------- spill & clean-cache I/O
def _fadvise_dontneed(fd: int, off: int = 0, nbytes: int = 0) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, off, nbytes, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _write_raw_tensor_bin(fp: Path, t_cpu: torch.Tensor) -> tuple[Path, tuple[int, ...], torch.dtype, int]:
    t_c = t_cpu.detach().cpu().contiguous()
    tb = int(t_c.numel()) * int(t_c.element_size())
    row_b = int(t_c[0].numel()) * int(t_c.element_size()) if (t_c.ndim >= 1 and t_c.shape[0] > 0) else tb
    fd = os.open(fp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with memoryview(t_c.view(torch.uint8).numpy()).cast("B") as mv:
            off = 0
            while off < len(mv):
                off += os.write(fd, mv[off:])
        _fadvise_dontneed(fd)
    finally:
        os.close(fd)
    return (fp, tuple(t_c.shape), t_c.dtype, row_b)


def _read_raw_tensor_slice(
    meta: tuple[Path, tuple[int, ...], torch.dtype, int], r0: int, r1: int, *, drop_cache: bool = True,
) -> torch.Tensor:
    fp, shape, dt, row_b = meta
    n_total = int(shape[0]) if shape else 0
    r0_c = max(0, min(n_total, int(r0)))
    r1_c = max(r0_c, min(n_total, int(r1)))
    n_rows = r1_c - r0_c
    if n_rows == 0:
        return torch.empty((0, *shape[1:]), dtype=dt)
    nbytes, off = n_rows * row_b, r0_c * row_b
    fd = os.open(fp, os.O_RDONLY)
    try:
        buf, rem, cur_off = bytearray(), nbytes, off
        while rem > 0:
            chunk = os.pread(fd, rem, cur_off)
            if not chunk:
                raise EOFError(f"{fp}: short read at byte {cur_off}")
            buf.extend(chunk)
            cur_off += len(chunk)
            rem -= len(chunk)
        if drop_cache:
            _fadvise_dontneed(fd, off, nbytes)
    finally:
        os.close(fd)
    return torch.frombuffer(buf, dtype=dt).reshape((n_rows, *shape[1:]))


def pwrite_raw_tensor_rows(
    cache_dir: Path, filename: str, t_cpu: torch.Tensor, row0: int, total_rows: int,
) -> dict[str, Any]:
    """Write a disjoint contiguous row slice into ``cache_dir/.tmp_<filename>`` at byte offset ``row0 * row_bytes``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    t_c = t_cpu.detach().cpu().contiguous()
    if t_c.ndim < 1 or int(t_c.shape[0]) <= 0:
        raise AutoSensitivityError(f"pwrite_raw_tensor_rows({filename}): expected non-empty tensor, got shape {tuple(t_c.shape)}")
    n_rows = int(t_c.shape[0])
    r0_i, tot_i = int(row0), int(total_rows)
    if r0_i < 0 or (r0_i + n_rows) > tot_i:
        raise AutoSensitivityError(f"pwrite_raw_tensor_rows({filename}): row slice [{r0_i}, {r0_i + n_rows}) out of [0, {tot_i})")
    row_b = int(t_c[0].numel()) * int(t_c.element_size())
    byte_off = r0_i * row_b
    tmp_name = f".tmp_{filename}"
    fp = cache_dir / tmp_name
    fd = os.open(fp, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        with memoryview(t_c.view(torch.uint8).numpy()).cast("B") as mv:
            written = 0
            while written < len(mv):
                written += os.pwrite(fd, mv[written:], byte_off + written)
        _fadvise_dontneed(fd, byte_off, n_rows * row_b)
    finally:
        os.close(fd)
    return {
        "file": filename,
        "tmp_file": tmp_name,
        "shape": [tot_i, *(int(x) for x in t_c.shape[1:])],
        "dtype": str(t_c.dtype),
        "row_bytes": int(row_b),
        "nbytes": int(tot_i) * int(row_b),
    }


class _TensorSpillStore:
    """Bounded-VRAM / bounded-RAM CPU / raw-binary disk spill store (shared by history, stream bank, and q-cache)."""

    def __init__(self, spill_dir: Path, mem_cap_bytes: int, *, prefix: str = "h",
                 vram_dev: torch.device | None = None, vram_cap_bytes: int = 0,
                 vram_reserve_gib: float | None = None):
        self.spill_dir, self.mem_cap_bytes, self._prefix = Path(spill_dir), max(0, int(mem_cap_bytes)), prefix
        self.vram_dev = vram_dev if (vram_dev is not None and vram_dev.type == "cuda") else None
        self.vram_cap_bytes = max(0, int(vram_cap_bytes)) if self.vram_dev is not None else 0
        self._vram_reserve_gib = None if vram_reserve_gib is None else float(vram_reserve_gib)
        self._vram: dict[int, torch.Tensor] = {}
        self._mem: dict[int, torch.Tensor] = {}
        self._disk: dict[int, tuple[Path, tuple[int, ...], torch.dtype, int]] = {}
        self._vram_bytes = self._mem_bytes = self._disk_bytes = self._seq = 0
        self.peak_live_slots = self.peak_live_bytes = 0

    def _record_peak(self) -> None:
        live_slots = len(self._vram) + len(self._mem) + len(self._disk)
        live_bytes = self._vram_bytes + self._mem_bytes + self._disk_bytes
        if live_slots > self.peak_live_slots:
            self.peak_live_slots = live_slots
        if live_bytes > self.peak_live_bytes:
            self.peak_live_bytes = live_bytes

    def put(self, key: int, t: torch.Tensor, *, first_wins: bool = False, overwrite_file: bool = False) -> None:
        from fitq.convert.runner import (
            proportional_vram_reserve_gib as _proportional_vram_reserve_gib,
            same_device as _same_device,
            vram_budget_bytes as _vram_budget_bytes,
        )

        if first_wins and (key in self._vram or key in self._mem or key in self._disk):
            return
        tb = int(t.numel()) * int(t.element_size())
        if not first_wins:
            self.pop(key, keep_disk=overwrite_file)
        put_reserve_gib = (
            self._vram_reserve_gib
            if self._vram_reserve_gib is not None
            else _proportional_vram_reserve_gib(self.vram_dev, max_gib=8.0, frac=0.15)
        )
        can_vram = (
            self.vram_dev is not None
            and _same_device(t.device, self.vram_dev)
            and (self._vram_bytes + tb <= self.vram_cap_bytes)
            and (tb <= _vram_budget_bytes(self.vram_dev, reserve_gib=put_reserve_gib))
        )
        if can_vram:
            self._vram[key] = t.detach().clone()
            self._vram_bytes += tb
            self._record_peak()
            return
        t_cpu = t.detach().to("cpu", copy=True).contiguous() if (first_wins or t.is_cuda) else t.detach().cpu().contiguous()
        if not (overwrite_file and key in self._disk) and (self._mem_bytes + tb <= self.mem_cap_bytes):
            if key in self._disk:
                old_m = self._disk.pop(key)
                self._disk_bytes = max(0, self._disk_bytes - (int(old_m[1][0]) * int(old_m[3]) if old_m[1] else 0))
            self._mem[key] = t_cpu
            self._mem_bytes += tb
            self._record_peak()
            return
        self.spill_dir.mkdir(parents=True, exist_ok=True)
        if overwrite_file and key in self._disk:
            old_m = self._disk[key]
            self._disk_bytes = max(0, self._disk_bytes - (int(old_m[1][0]) * int(old_m[3]) if old_m[1] else 0))
            fp = old_m[0]
        else:
            fp = self.spill_dir / f"{self._prefix}{self._seq if first_wins else key:03d}.bin"
        self._seq += 1
        meta = _write_raw_tensor_bin(fp, t_cpu)
        self._disk[key] = meta
        self._disk_bytes += int(meta[1][0]) * int(meta[3]) if meta[1] else tb
        del t_cpu
        self._record_peak()

    def alloc_slot(self, t: torch.Tensor) -> int:
        k = self._seq
        self._seq += 1
        self.put(k, t)
        return k

    def get_slice(self, key: int, r0: int, r1: int, *, drop_cache: bool = False) -> torch.Tensor:
        return self._mem[key][r0:r1] if key in self._mem else _read_raw_tensor_slice(self._disk[key], r0, r1, drop_cache=drop_cache)

    def get_full(self, key: int, *, drop_cache: bool = False) -> torch.Tensor:
        return self._mem[key] if key in self._mem else self.get_slice(key, 0, int(self._disk[key][1][0]), drop_cache=drop_cache)

    def get(self, key: int, dev: torch.device) -> torch.Tensor | None:
        from fitq.convert.runner import same_device as _same_device

        if key in self._vram:
            t = self._vram[key]
            return t if _same_device(t.device, dev) else t.to(dev)
        if key in self._mem:
            return self._mem[key].to(dev)
        if key in self._disk:
            return self.get_full(key, drop_cache=True).to(dev)
        return None

    def can_fit_in_mem_or_vram(self, t: torch.Tensor) -> bool:
        from fitq.convert.runner import (
            proportional_vram_reserve_gib as _proportional_vram_reserve_gib,
            same_device as _same_device,
            vram_budget_bytes as _vram_budget_bytes,
        )

        tb = int(t.numel()) * int(t.element_size())
        if (
            self.vram_dev is not None
            and _same_device(t.device, self.vram_dev)
            and (self._vram_bytes + tb <= self.vram_cap_bytes)
            and (tb <= _vram_budget_bytes(self.vram_dev, reserve_gib=_proportional_vram_reserve_gib(self.vram_dev, max_gib=8.0, frac=0.15)))
        ):
            return True
        return (self._mem_bytes + tb) <= self.mem_cap_bytes

    def pop_matching(self, pred: Callable[[int], bool]) -> None:
        keys = [k for k in (set(self._vram) | set(self._mem) | set(self._disk)) if pred(k)]
        for k in keys:
            self.pop(k)

    def pop(self, key: int, *, keep_disk: bool = False) -> None:
        if key in self._vram:
            old = self._vram.pop(key)
            self._vram_bytes = max(0, self._vram_bytes - int(old.numel()) * int(old.element_size()))
        if key in self._mem:
            old = self._mem.pop(key)
            self._mem_bytes = max(0, self._mem_bytes - int(old.numel()) * int(old.element_size()))
        if not keep_disk and key in self._disk:
            old_m = self._disk.pop(key)
            self._disk_bytes = max(0, self._disk_bytes - (int(old_m[1][0]) * int(old_m[3]) if old_m[1] else 0))
            Path(old_m[0]).unlink(missing_ok=True)

    @property
    def disk_count(self) -> int:
        return len(self._disk)

    def clear(self) -> None:
        self._vram.clear()
        self._mem.clear()
        for meta in self._disk.values():
            Path(meta[0]).unlink(missing_ok=True)
        self._disk.clear()
        self._vram_bytes = self._mem_bytes = self._disk_bytes = 0
        if self.spill_dir.exists():
            shutil.rmtree(self.spill_dir, ignore_errors=True)

    close = clear


class _OverlayHist:
    """Per-stream history view over clean store with mutated overrides."""

    def __init__(self, base: Any, overrides: dict[int, int], slice_fn):
        self.base, self.overrides, self.slice_fn = base, overrides, slice_fn

    def get_slice(self, idx: int, r0: int, r1: int) -> torch.Tensor:
        if idx in self.overrides:
            return self.slice_fn(self.overrides[idx], r0, r1)
        return self.base.get_slice(idx, r0, r1) if hasattr(self.base, "get_slice") else self.base[idx][r0:r1]


def _clean_cache_sig(
    model_path: Path, ids: torch.Tensor, domains: list[str], n_layers: int, sched: list[tuple[int, int]],
    dtype: torch.dtype, is_moe: bool, n_experts: int, *, route_rows: int | str | None = None,
    sensitivity_mode: str = "1pt-legacy", seed: int = 0, kl_mask: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    from fitq.convert.sources import _mask_sha256
    from fitq.text.kl_mask import kl_mask_sha256 as _kl_mask_sha256

    cfg_p = model_path / "config.json"
    ids_c = ids.detach().cpu().contiguous()
    rr_val: int | str = int(ids_c.shape[0]) if route_rows is None else (str(route_rows) if isinstance(route_rows, str) else int(route_rows))
    sig: dict[str, Any] = {
        "format": CLEAN_CACHE_FORMAT,
        "config_sha256": hashlib.sha256(cfg_p.read_bytes()).hexdigest() if cfg_p.is_file() else "",
        "ids_sha256": hashlib.sha256(ids_c.view(torch.uint8).numpy().tobytes()).hexdigest(),
        "rows": int(ids_c.shape[0]), "route_rows": rr_val, "seq_len": int(ids_c.shape[1]),
        "domains": list(domains), "n_layers": int(n_layers),
        "schedule": [[int(l), int(p)] for l, p in sched],
        "dtype": str(dtype), "is_moe": bool(is_moe), "n_experts": int(n_experts),
    }
    if kl_mask is not None:
        sig["kl_mask_sha256"] = _kl_mask_sha256(kl_mask)
    if valid_mask is not None:
        sig["valid_mask_sha256"] = _mask_sha256(valid_mask)
    if sensitivity_mode != "1pt-legacy":
        sig["sensitivity_mode"] = str(sensitivity_mode)
        sig["a8_seed"] = int(seed)
    return sig


def _write_clean_bin(cache_dir: Path, filename: str, t_cpu: torch.Tensor) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst, tmp = cache_dir / filename, cache_dir / f".{filename}.tmp.{os.getpid()}"
    meta = _write_raw_tensor_bin(tmp, t_cpu)
    os.replace(tmp, dst)
    return {"file": filename, "shape": [int(x) for x in meta[1]], "dtype": str(meta[2]),
            "row_bytes": int(meta[3]), "nbytes": int(dst.stat().st_size)}


class _ReadOnlyCleanStore:
    """Verified read-only view of a shared clean-pass activation cache across shards."""

    def __init__(self, cache_dir: Path, want_sig: dict[str, Any]):
        self.cache_dir, meta_p = Path(cache_dir), Path(cache_dir) / "clean_meta.json"
        if not meta_p.is_file():
            raise AutoSensitivityError(f"--clean-cache {cache_dir}: missing clean_meta.json")
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise AutoSensitivityError(f"--clean-cache {cache_dir}: unreadable clean_meta.json: {e}") from None
        have_sig = meta.get("signature")
        if have_sig != want_sig:
            diffs = [f"{k}: {have_sig.get(k) if isinstance(have_sig, dict) else None!r} != {want_sig[k]!r}"
                     for k in want_sig if not isinstance(have_sig, dict) or have_sig.get(k) != want_sig[k]]
            raise AutoSensitivityError(f"--clean-cache {cache_dir}: signature mismatch ({'; '.join(diffs[:4])})")
        entries = meta.get("entries") or {}
        self._disk = {idx: self._parse_entry(entries.get(str(idx)), f"entry {idx}") for idx in range(len(want_sig["schedule"]) + 1)}
        self._final_norm = self._parse_entry(meta.get("final_norm"), "final_norm entry")
        self._views: OrderedDict[int | str, torch.Tensor] = OrderedDict()
        self._max_views = 4
        self.route_counts: dict[str, dict[str, list[int]]] | None = meta.get("route_counts")
        self.route_rows_used: int | None = int(meta["route_rows_used"]) if meta.get("route_rows_used") is not None else None

    def _parse_entry(self, ent: Any, label: str) -> tuple[Path, tuple[int, ...], torch.dtype, int]:
        if not isinstance(ent, dict):
            raise AutoSensitivityError(f"--clean-cache {self.cache_dir}: missing {label}")
        fp = self.cache_dir / str(ent["file"])
        if not fp.is_file():
            raise AutoSensitivityError(f"--clean-cache {self.cache_dir}: missing file {fp.name}")
        if fp.stat().st_size != int(ent["nbytes"]):
            raise AutoSensitivityError(f"--clean-cache {self.cache_dir}: {fp.name} size {fp.stat().st_size} != expected {ent['nbytes']}")
        dt = _DTYPE_BY_STR.get(str(ent["dtype"]))
        if dt is None:
            raise AutoSensitivityError(f"--clean-cache {self.cache_dir}: unsupported dtype {ent['dtype']!r}")
        return (fp, tuple(int(x) for x in ent["shape"]), dt, int(ent["row_bytes"]))

    def _view(self, key: int | str, meta: tuple[Path, tuple[int, ...], torch.dtype, int]) -> torch.Tensor:
        t = self._views.get(key)
        if t is not None:
            self._views.move_to_end(key)
            return t
        fp, shape, dt, _row_b = meta
        numel = math.prod(shape) if shape else 0
        if numel == 0:
            t = torch.empty(shape, dtype=dt)
        else:
            # Read-only MAP_SHARED|PROT_READ mmap prevents COW private-RAM inflation on GPU H2D transfers.
            with open(fp, "rb") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                t = torch.frombuffer(mm, dtype=dt, count=numel).reshape(shape)
        self._views[key] = t
        while len(self._views) > self._max_views:
            self._views.popitem(last=False)
        return t

    def get_slice(self, idx: int, r0: int, r1: int) -> torch.Tensor:
        return self._view(idx, self._disk[idx])[r0:r1]

    def get_full(self, idx: int) -> torch.Tensor:
        return self._view(idx, self._disk[idx])

    def get_final_norm(self) -> torch.Tensor:
        return self._view("final_norm", self._final_norm)

    def close(self) -> None:
        self._views.clear()


# ---------------------------------------------------------------------------------------------------- clean-shard merge & waves
def parse_row_slice(spec: str, *, flag_name: str = "--route-only-slice") -> tuple[int, int]:
    """Parse half-open row slice ``r0:r1`` with ``0 <= r0 < r1``."""
    parts = str(spec).strip().split(":")
    if len(parts) != 2:
        raise AutoSensitivityError(f"{flag_name} {spec!r}: expected r0:r1 (e.g. 0:16)")
    try:
        r0, r1 = int(parts[0]), int(parts[1])
    except ValueError:
        raise AutoSensitivityError(f"{flag_name} {spec!r}: bounds must be integers") from None
    if r0 < 0 or r1 <= r0:
        raise AutoSensitivityError(f"{flag_name} {spec!r}: require 0 <= r0 < r1")
    return r0, r1


def accumulate_route_counts(dst: dict[str, dict[str, list[int]]], src: dict[str, dict[str, list[int]]] | None) -> None:
    """Exact integer elementwise addition of ``src`` MoE route_counts into ``dst``."""
    if not isinstance(src, dict):
        return
    for dom, by_l in src.items():
        if not isinstance(by_l, dict):
            continue
        d_dst = dst.setdefault(str(dom), {})
        for lk, vec in by_l.items():
            if not isinstance(vec, list):
                continue
            lk_s = str(lk)
            if lk_s not in d_dst:
                d_dst[lk_s] = [int(x) for x in vec]
            else:
                cur = d_dst[lk_s]
                if len(cur) != len(vec):
                    raise AutoSensitivityError(f"route_counts length mismatch for domain={dom!r} layer={lk_s}: {len(cur)} != {len(vec)}")
                for i, v in enumerate(vec):
                    cur[i] += int(v)


def merge_clean_shards(cache_dir: Path | str, num_shards: int) -> dict[str, Any]:
    """Verify and atomically finalize ``N`` parallel ``--clean-shard`` outputs (+ optional ``--route-only-slice`` waves)."""
    from fitq.convert.runner import check_cold_expert_coverage as _check_cold_expert_coverage
    from fitq.convert.runtime.atomic import atomic_write_json

    cdir = Path(cache_dir)
    n = int(num_shards)
    if n < 1:
        raise AutoSensitivityError(f"--clean-merge: expected N >= 1, got {num_shards!r}")
    shard_paths = [cdir / f"clean_shard_{i}.json" for i in range(n)]
    shards: list[dict[str, Any]] = []
    for i, sp in enumerate(shard_paths):
        if not sp.is_file():
            raise AutoSensitivityError(f"--clean-merge: missing {sp.name} in {cdir}")
        try:
            doc = json.loads(sp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise AutoSensitivityError(f"--clean-merge: unreadable {sp.name}: {e}") from None
        if not isinstance(doc, dict) or doc.get("format") != CLEAN_SHARD_FORMAT:
            raise AutoSensitivityError(f"--clean-merge: {sp.name} has unexpected format {doc.get('format') if isinstance(doc, dict) else None!r}")
        if int(doc.get("shard", -1)) != i or int(doc.get("num_shards", -1)) != n:
            raise AutoSensitivityError(f"--clean-merge: {sp.name} claims shard {doc.get('shard')}/{doc.get('num_shards')}, expected {i}/{n}")
        shards.append(doc)

    ref = shards[0]
    ref_sig = ref.get("signature")
    if not isinstance(ref_sig, dict):
        raise AutoSensitivityError("--clean-merge: shard 0 missing signature")
    total_rows = int(ref["total_rows"])
    is_moe = bool(ref.get("is_moe"))
    n_experts = int(ref.get("n_experts") or 0)
    n_layers = int(ref.get("n_layers") or 0)
    domains = list(ref.get("domains") or [])

    row_ranges: list[tuple[int, int]] = []
    extra_ranges: list[tuple[int, int]] = []
    entries_ref: dict[str, dict[str, Any]] | None = None
    fn_ref: dict[str, Any] | None = None
    route_counts: dict[str, dict[str, list[int]]] = {d: {} for d in domains} if (is_moe and n_experts > 0) else {}
    total_route_rows = 0

    for i, doc in enumerate(shards):
        if doc.get("signature") != ref_sig:
            raise AutoSensitivityError(f"--clean-merge: clean_shard_{i}.json signature mismatch against shard 0")
        for k in ("total_rows", "is_moe", "n_experts", "n_layers", "domains"):
            if doc.get(k) != ref.get(k):
                raise AutoSensitivityError(f"--clean-merge: clean_shard_{i}.json mismatch on {k!r}")
        rr = doc.get("row_range")
        if not (isinstance(rr, list) and len(rr) == 2):
            raise AutoSensitivityError(f"--clean-merge: clean_shard_{i}.json malformed row_range {rr!r}")
        r0, r1 = int(rr[0]), int(rr[1])
        if r0 < 0 or r1 < r0 or r1 > total_rows:
            raise AutoSensitivityError(f"--clean-merge: clean_shard_{i}.json row_range [{r0}, {r1}) out of [0, {total_rows})")
        if r1 > r0:
            row_ranges.append((r0, r1))
            if entries_ref is None:
                entries_ref = doc.get("entries")
                fn_ref = doc.get("final_norm")
            elif doc.get("entries") != entries_ref or doc.get("final_norm") != fn_ref:
                raise AutoSensitivityError(f"--clean-merge: clean_shard_{i}.json tensor metadata disagrees with prior shard")
        er = doc.get("extra_row_range")
        if isinstance(er, list) and len(er) == 2 and int(er[1]) > int(er[0]):
            extra_ranges.append((int(er[0]), int(er[1])))
        if is_moe and n_experts > 0:
            accumulate_route_counts(route_counts, doc.get("route_counts"))
        total_route_rows += int(doc.get("route_rows_used") or 0)

    # Verify exact disjoint contiguous partition of [0, total_rows)
    row_ranges.sort()
    cursor = 0
    for r0, r1 in row_ranges:
        if r0 != cursor:
            raise AutoSensitivityError(f"--clean-merge: KL row_ranges do not form contiguous partition of [0, {total_rows}): {row_ranges}")
        cursor = r1
    if cursor != total_rows:
        raise AutoSensitivityError(f"--clean-merge: KL row_ranges cover [0, {cursor}), expected [0, {total_rows})")
    if extra_ranges:
        extra_ranges.sort()
        ecur = 0
        for e0, e1 in extra_ranges:
            if e0 != ecur:
                raise AutoSensitivityError(f"--clean-merge: extra_row_ranges have gap/overlap: {extra_ranges}")
            ecur = e1

    # Merge any Phase-2 adaptive --route-only-slice files
    route_files = sorted(cdir.glob("clean_route_*.json"))
    route_slices: list[tuple[int, int, Path, dict[str, Any]]] = []
    for rf in route_files:
        try:
            rdoc = json.loads(rf.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise AutoSensitivityError(f"--clean-merge: unreadable {rf.name}: {e}") from None
        if not isinstance(rdoc, dict) or rdoc.get("format") != CLEAN_ROUTE_FORMAT:
            raise AutoSensitivityError(f"--clean-merge: {rf.name} has unexpected format {rdoc.get('format') if isinstance(rdoc, dict) else None!r}")
        if rdoc.get("signature") != ref_sig:
            raise AutoSensitivityError(f"--clean-merge: {rf.name} signature mismatch against clean shards")
        sl = rdoc.get("slice")
        if not (isinstance(sl, list) and len(sl) == 2 and int(sl[0]) >= 0 and int(sl[1]) > int(sl[0])):
            raise AutoSensitivityError(f"--clean-merge: {rf.name} malformed slice {sl!r}")
        route_slices.append((int(sl[0]), int(sl[1]), rf, rdoc))
    route_slices.sort(key=lambda t: (t[0], t[1]))
    rcur = 0
    for a0, a1, rf, rdoc in route_slices:
        if a0 != rcur:
            raise AutoSensitivityError(f"--clean-merge: adaptive route slice {rf.name} [{a0}, {a1}) has gap/overlap at cursor {rcur}")
        rcur = a1
        if is_moe and n_experts > 0:
            accumulate_route_counts(route_counts, rdoc.get("route_counts"))
        total_route_rows += int(rdoc.get("rows_used") or (a1 - a0))

    if not isinstance(entries_ref, dict) or not isinstance(fn_ref, dict):
        raise AutoSensitivityError("--clean-merge: no shard produced activation cache entries")
    n_steps = len(ref_sig.get("schedule") or []) + 1
    clean_entries: dict[str, dict[str, Any]] = {}
    renames: list[tuple[Path, Path]] = []
    for idx in range(n_steps):
        ent = entries_ref.get(str(idx))
        if not isinstance(ent, dict):
            raise AutoSensitivityError(f"--clean-merge: missing activation entry {idx}")
        tmp_p = cdir / str(ent.get("tmp_file") or f".tmp_{ent['file']}")
        dst_p = cdir / str(ent["file"])
        if not tmp_p.is_file():
            raise AutoSensitivityError(f"--clean-merge: missing temp activation file {tmp_p.name}")
        if tmp_p.stat().st_size != int(ent["nbytes"]):
            raise AutoSensitivityError(
                f"--clean-merge: {tmp_p.name} size {tmp_p.stat().st_size} != expected {ent['nbytes']}"
            )
        renames.append((tmp_p, dst_p))
        clean_entries[str(idx)] = {k: v for k, v in ent.items() if k != "tmp_file"}

    fn_tmp = cdir / str(fn_ref.get("tmp_file") or f".tmp_{fn_ref['file']}")
    fn_dst = cdir / str(fn_ref["file"])
    if not fn_tmp.is_file():
        raise AutoSensitivityError(f"--clean-merge: missing temp final_norm file {fn_tmp.name}")
    if fn_tmp.stat().st_size != int(fn_ref["nbytes"]):
        raise AutoSensitivityError(f"--clean-merge: {fn_tmp.name} size {fn_tmp.stat().st_size} != expected {fn_ref['nbytes']}")
    renames.append((fn_tmp, fn_dst))
    fn_meta = {k: v for k, v in fn_ref.items() if k != "tmp_file"}

    if is_moe and n_experts > 0:
        if sum(sum(c) for dm in route_counts.values() for c in dm.values()) <= 0:
            raise AutoSensitivityError("MoE route_counts captured 0 routed tokens across clean shards")
        _check_cold_expert_coverage(route_counts, n_layers=n_layers, n_experts=n_experts)

    for src_p, dst_p in renames:
        os.replace(src_p, dst_p)

    meta_p = cdir / "clean_meta.json"
    atomic_write_json(
        meta_p,
        {
            "signature": ref_sig,
            "entries": clean_entries,
            "final_norm": fn_meta,
            "route_counts": route_counts if (is_moe and n_experts > 0) else None,
            "route_rows_used": int(total_route_rows),
        },
        indent=2,
        sort_keys=True,
        trailing_newline=True,
    )
    for sp in shard_paths:
        sp.unlink(missing_ok=True)
    for _, _, rf, _ in route_slices:
        rf.unlink(missing_ok=True)
    return {
        "path": str(meta_p),
        "clean_only": True,
        "clean_merge": n,
        "route_rows_used": int(total_route_rows),
    }


def resolve_stream_wave_size(
    stream_wave_size: int | str | None,
    *,
    stream_ram_cap_bytes: int,
    slot_bytes: int,
    est_live_slots_per_stream: int,
    total_streams: int,
    has_history: bool,
    num_shards: int = 1,
) -> int:
    """Resolve ``--stream-wave-size`` (``'auto'`` or positive int) for bounded-RAM wave propagation.

    Divides ``stream_ram_cap_bytes`` by ``num_shards`` (default ``1``) and sizes waves from
    the per-shard RAM budget (clamped to ``[2, total_streams]``) so multi-GPU 64-128 GiB hosts
    stay memory-bounded with zero spill while high-RAM servers finish in 1-2 fast sweeps.
    """
    is_auto = stream_wave_size is None or (isinstance(stream_wave_size, str) and stream_wave_size.strip().lower() == "auto")
    if isinstance(num_shards, bool) or int(num_shards) < 1:
        raise AutoSensitivityError(f"num_shards must be a positive integer, got {num_shards!r}")
    if not is_auto:
        if isinstance(stream_wave_size, bool):
            raise AutoSensitivityError(f"--stream-wave-size must be 'auto' or a positive integer, got {stream_wave_size!r}")
        try:
            val = int(stream_wave_size)
        except (TypeError, ValueError):
            raise AutoSensitivityError(f"--stream-wave-size must be 'auto' or a positive integer, got {stream_wave_size!r}") from None
        if val < 1:
            raise AutoSensitivityError(f"--stream-wave-size must be >= 1, got {val}")
        return val
    tot_s = max(0, int(total_streams))
    if tot_s <= 1:
        return max(1, tot_s)
    per_stream_bytes = max(1, int(est_live_slots_per_stream)) * max(1, int(slot_bytes))
    per_shard_cap_b = max(0, int(stream_ram_cap_bytes)) // int(num_shards)
    # Tiny synthetic tensors (< 64 MiB total AND within per-shard RAM cap) stay single-wave.
    if tot_s * per_stream_bytes <= min(per_shard_cap_b, 64 << 20):
        return tot_s
    fit = int(per_shard_cap_b // per_stream_bytes)
    return max(2, min(tot_s, fit))


def enumerate_layer_stream_items(
    l: int,
    layer_units: list[Any],
    *,
    is_anchor: bool,
    my_direct_uids: set[str],
    is_2pt: bool,
    sub_order: tuple[str, ...],
) -> list[tuple[str, str | None]]:
    """Return per-probe-tag atomic stream descriptors ``('direct', uid) | ('submap', grp) | ('map', None)`` for layer ``l``."""
    grp_fn = (lambda u: _role_group_of_unit(u.uid, u.role)) if is_2pt else (lambda u: _sublayer_of_role(u.role))
    nonempty_grps = [(g, us) for g in sub_order if (us := [u for u in layer_units if grp_fn(u) == g])]
    need_submap = bool(is_anchor and len(nonempty_grps) >= 2)
    direct_units = [u for u in layer_units if u.uid in my_direct_uids]
    single_grp_by_uid = {us[0].uid: g for g, us in nonempty_grps if len(us) == 1} if need_submap else {}
    direct_covered_grps = {single_grp_by_uid[u.uid] for u in direct_units if u.uid in single_grp_by_uid}
    items: list[tuple[str, str | None]] = [("direct", u.uid) for u in direct_units]
    if need_submap:
        items.extend(("submap", g) for g, _ in nonempty_grps if g not in direct_covered_grps)
    if is_anchor:
        items.append(("map", None))
    return items


def plan_stream_waves(
    origin_layers: list[int],
    by_layer: dict[int, list[Any]],
    *,
    my_anchor_layers: set[int],
    my_direct_uids: set[str],
    probe_tags: tuple[str, ...],
    is_2pt: bool,
    sub_order: tuple[str, ...],
    wave_size: int,
) -> tuple[list[dict[int, dict[str, dict[str, Any]]]], int]:
    """Partition shard stream origins into ascending waves each emitting ``<= wave_size`` streams."""
    w_lim = max(1, int(wave_size))
    waves: list[dict[int, dict[str, dict[str, Any]]]] = []
    cur_wave: dict[int, dict[str, dict[str, Any]]] = {}
    cur_count = 0
    total_streams = 0

    def _flush() -> None:
        nonlocal cur_wave, cur_count
        if cur_count > 0:
            waves.append(cur_wave)
            cur_wave = {}
            cur_count = 0

    def _add_item(l_i: int, pt_i: str, kind: str, ident: str | None) -> None:
        nonlocal cur_count
        l_map = cur_wave.setdefault(l_i, {})
        wf = l_map.setdefault(pt_i, {"direct_uids": set(), "sub_grps": set(), "map": False})
        if kind == "direct" and ident is not None:
            wf["direct_uids"].add(ident)
        elif kind == "submap" and ident is not None:
            wf["sub_grps"].add(ident)
        elif kind == "map":
            wf["map"] = True
        cur_count += 1

    for l in sorted(origin_layers):
        items_pt = enumerate_layer_stream_items(
            l, by_layer.get(l, []), is_anchor=(l in my_anchor_layers),
            my_direct_uids=my_direct_uids, is_2pt=is_2pt, sub_order=sub_order,
        )
        c_pt = len(items_pt)
        if c_pt == 0:
            continue
        c_layer = c_pt * len(probe_tags)
        total_streams += c_layer
        if c_layer <= w_lim:
            if cur_count + c_layer > w_lim:
                _flush()
            for pt in probe_tags:
                for kind, ident in items_pt:
                    _add_item(l, pt, kind, ident)
        elif c_pt <= w_lim:
            for pt in probe_tags:
                if cur_count + c_pt > w_lim:
                    _flush()
                for kind, ident in items_pt:
                    _add_item(l, pt, kind, ident)
        else:
            for pt in probe_tags:
                idx = 0
                while idx < c_pt:
                    rem = c_pt - idx
                    if cur_count > 0 and (cur_count + rem) > w_lim and (w_lim - cur_count) < min(rem, w_lim):
                        _flush()
                    take = min(rem, w_lim - cur_count)
                    for kind, ident in items_pt[idx : idx + take]:
                        _add_item(l, pt, kind, ident)
                    idx += take
                    if cur_count >= w_lim:
                        _flush()
    _flush()
    return waves, total_streams


# ---------------------------------------------------------------------------------------------------- v1.0.4 guardrails
SENS_RICH_SCORED_TOKENS = 256
SENS_ACTIVE_FRAC_THRESHOLD = 0.90
SENS_SINGLE_DOC_MAX_ROWS_CAP = 64
SENS_MIN_DOMAIN_SCORED_TOKENS = 2500


def _row_scored_token_counts(
    B: int, S: int, *, kl_mask: torch.Tensor | None = None, valid_mask: torch.Tensor | None = None,
) -> list[int]:
    """Exact per-row scored-token counts matching ``_stream_kl_batched`` causal next-token alignment."""
    if kl_mask is None and valid_mask is None:
        return [max(1, int(S))] * int(B)
    counts: list[int] = []
    for r in range(int(B)):
        if kl_mask is not None:
            pm = kl_mask[r, 1:].bool() if S > 1 else kl_mask[r, :1].bool()
            if valid_mask is not None:
                pm = pm & (valid_mask[r, 1:].bool() if S > 1 else valid_mask[r, :1].bool())
            n = int(pm.sum().item())
            if n == 0 and valid_mask is not None:
                n = int(valid_mask[r].bool().sum().item())
            counts.append(n if n > 0 else max(1, int(S) - 1))
        else:
            assert valid_mask is not None
            n = int(valid_mask[r].bool().sum().item())
            counts.append(n if n > 0 else max(1, int(S)))
    return counts


def _weighted_domain_mean(
    row_vals: list[float], r_idxs: list[int], row_weights: list[int | float] | None = None,
) -> float:
    """Scored-token-weighted domain mean (reduces identically to standard mean on equal-length rows)."""
    if not r_idxs:
        return 0.0
    if row_weights is not None:
        w_sum = sum(max(0.0, float(row_weights[r])) for r in r_idxs)
        if w_sum > 0.0:
            return sum(float(row_vals[r]) * max(0.0, float(row_weights[r])) for r in r_idxs) / w_sum
    return sum(float(row_vals[r]) for r in r_idxs) / float(len(r_idxs))


def _sens_kl_mask_tiers(full_kl_mask: torch.Tensor | None, n_pool: int, seq: int, min_pref: int) -> list[int] | None:
    """3-tier priority (0: >=256 scored tokens, 1: >=min_pref, 2: fallback) for sensitivity row selection."""
    if full_kl_mask is None:
        return None
    rich_pref = min(SENS_RICH_SCORED_TOKENS, max(int(min_pref), int(seq) // 4))
    tiers: list[int] = []
    for i in range(int(n_pool)):
        n = int(full_kl_mask[i].bool().sum().item())
        tiers.append(0 if n >= rich_pref else (1 if n >= int(min_pref) else 2))
    return tiers


def _resolve_sens_max_rows(
    max_rows: int, seq: int, n_pool: int, *,
    valid_mask: torch.Tensor | None, kl_mask: torch.Tensor | None = None,
    domains: list[str] | None = None, cap: int = SENS_SINGLE_DOC_MAX_ROWS_CAP,
) -> int:
    """Scale sensitivity row budget in variable-length ``single-doc`` mode to match packed active tokens."""
    req = min(max(1, int(max_rows)), max(1, int(n_pool)))
    if valid_mask is None or int(n_pool) <= req or int(seq) <= 0:
        return req
    act = torch.clamp(valid_mask[: int(n_pool)].bool().sum(dim=1), max=int(seq)).float()
    mean_frac = float(act.mean().item()) / float(seq)
    if mean_frac >= SENS_ACTIVE_FRAC_THRESHOLD:
        return req
    eff_cap = min(int(n_pool), max(req, min(int(cap), req * 2)))
    scaled = int(math.ceil(float(req) / max(0.25, mean_frac)))
    if kl_mask is not None and domains and int(seq) >= 256:
        dom_scored: dict[str, list[int]] = {}
        km_cnts = torch.clamp(kl_mask[: int(n_pool)].bool().sum(dim=1), max=int(seq)).tolist()
        for d, c in zip(domains[: int(n_pool)], km_cnts):
            dom_scored.setdefault(d, []).append(int(c))
        n_doms = max(1, len(dom_scored))
        min_dom_mean = min(
            (sum(sorted(vs, reverse=True)[: max(1, eff_cap // n_doms)]) / float(max(1, min(len(vs), eff_cap // n_doms))))
            for vs in dom_scored.values() if vs
        )
        if min_dom_mean > 0.0:
            per_dom_need = int(math.ceil(float(SENS_MIN_DOMAIN_SCORED_TOKENS) / max(64.0, min_dom_mean)))
            scaled = max(scaled, per_dom_need * n_doms)
    return min(eff_cap, max(req, scaled))


def _default_ple_cache_bytes(avail_bytes: int, num_shards: int) -> int | None:
    """Per-shard host PLE/n-gram lookup cache cap (``None`` honors explicit ``PLE_CACHE_BYTES`` env)."""
    if os.environ.get("PLE_CACHE_BYTES", "").strip():
        return None
    n, avail = max(1, int(num_shards)), max(0, int(avail_bytes))
    return min(8 << 30, max(512 << 20, avail // (20 * n)))


def _is_tmpfs_path(path: Path | None) -> bool:
    """Return True if ``path`` resides on a RAM-backed tmpfs/ramfs mount (e.g. ``/dev/shm``)."""
    if path is None:
        return False
    p_str = os.path.abspath(str(path))
    best_mp, best_fs = "", ""
    try:
        with open("/proc/mounts", "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                parts = ln.split()
                if len(parts) < 3:
                    continue
                mp, fs = parts[1].replace("\\040", " "), parts[2]
                if p_str == mp or p_str.startswith(mp.rstrip("/") + "/"):
                    if len(mp) > len(best_mp):
                        best_mp, best_fs = mp, fs
    except OSError:
        return p_str == "/dev/shm" or p_str.startswith("/dev/shm/")
    return best_fs in ("tmpfs", "ramfs", "devtmpfs")


def _shm_dir_bytes(path: Path | None, *, fallback_bytes: int = 0) -> int:
    """Return RAM bytes held by a tmpfs/``/dev/shm`` clean-cache directory (``0`` on disk)."""
    if not _is_tmpfs_path(path):
        return 0
    assert path is not None
    total = 0
    try:
        if path.is_dir():
            for child in path.iterdir():
                if child.is_file():
                    total += int(child.stat().st_size)
    except OSError:
        pass
    return total if total > 0 else max(0, int(fallback_bytes))


def _default_stream_ram_cap_bytes(
    avail_bytes: int, num_shards: int, *, extra_per_shard_bytes: int = 0, shm_cache_bytes: int = 0,
) -> int:
    """Size per-shard sensitivity stream RAM cache from cgroup-aware available host RAM.

    Subtracts ``shm_cache_bytes`` (RAM-backed ``/dev/shm`` clean-cache footprint charged to
    the same cgroup ``shmem``) before applying the 60% / headroom aggregate cap.
    """
    n, extra = max(1, int(num_shards)), max(0, int(extra_per_shard_bytes))
    eff_avail = max(0, int(avail_bytes) - max(0, int(shm_cache_bytes)))
    headroom = (8 << 30) + ((10 << 30) + extra) * n
    agg_cap = min(int(eff_avail * 0.60), max(0, eff_avail - headroom))
    if agg_cap == 0 and eff_avail > 0:
        agg_cap = int(eff_avail * 0.25)
    return max(256 << 20, agg_cap // n)



