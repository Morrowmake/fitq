# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Pure-math stand-in quantization, floor-cancelling 2-point curve fitting, and regime interpolation for auto_sensitivity."""
from __future__ import annotations

from collections import OrderedDict
import functools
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
from fitq.budget.sens_io import (
    AutoSensitivityError,
    CLEAN_CACHE_FORMAT,
    CLEAN_ROUTE_FORMAT,
    CLEAN_SHARD_FORMAT,
    SENS_ACTIVE_FRAC_THRESHOLD,
    SENS_MIN_DOMAIN_SCORED_TOKENS,
    SENS_RICH_SCORED_TOKENS,
    SENS_SINGLE_DOC_MAX_ROWS_CAP,
    _DTYPE_BY_STR,
    _OverlayHist,
    _ReadOnlyCleanStore,
    _TensorSpillStore,
    _clean_cache_sig,
    _default_ple_cache_bytes,
    _default_stream_ram_cap_bytes,
    _fadvise_dontneed,
    _is_tmpfs_path as _sens_io_is_tmpfs_path,
    _read_raw_tensor_slice,
    _resolve_sens_max_rows,
    _role_group_of_unit,
    _row_scored_token_counts,
    _sens_kl_mask_tiers,
    _sublayer_of_role,
    _sublayer_of_uid,
    _weighted_domain_mean,
    _write_clean_bin,
    _write_raw_tensor_bin,
    accumulate_route_counts,
    enumerate_layer_stream_items,
    merge_clean_shards,
    parse_row_slice,
    plan_stream_waves,
    pwrite_raw_tensor_rows,
    resolve_stream_wave_size,
)

SHARD_FORMAT = "fitq-sensitivity-shard/2"

ADAPTIVE_ROUTE_MIN_HITS = 10
ADAPTIVE_ROUTE_TAIL_FRAC = 0.05
ADAPTIVE_ROUTE_SPEARMAN_TARGET = 0.99
ADAPTIVE_ROUTE_DEAD_EXPERT_SPEARMAN = 0.995
ADAPTIVE_ROUTE_DEAD_EXPERT_CONSECUTIVE = 2




TRUNK_PROBE_BITS = 5
SENSITIVITY_MODES: tuple[str, ...] = ("2pt-fp32", "1pt-legacy")
DEFAULT_SENSITIVITY_MODE = "2pt-fp32"

# Gaussian-sigma clipped rotated stand-in probe specs: name -> (qmax, clip_sigma)
PROBE_SPECS: dict[str, tuple[float, float]] = {
    "t2_eq": (3.0, 2.70),     # realized post-RHT rel_mse ~ 0.0680 (matches t2   = 0.06800)
    "t2p5_eq": (4.0, 2.55),   # realized post-RHT rel_mse ~ 0.0355 (matches t2p5 = 0.03520)
    "t3_eq": (6.0, 2.88),     # realized post-RHT rel_mse ~ 0.0198 (matches t3   = 0.01910)
    "t3p5_eq": (10.0, 3.29),  # realized post-RHT rel_mse ~ 0.0091 (matches t3p5 = 0.00914)
    "t4_eq": (15.0, 3.55),    # realized post-RHT rel_mse ~ 0.0047 (matches t4   = 0.00452)
    "t5_eq": (31.0, 3.85),    # realized post-RHT rel_mse ~ 0.00116 (matches t5  = 0.00115)
    "t6_eq": (66.0, 3.91),    # realized post-RHT rel_mse ~ 0.00030 (matches t6  = 0.000303)
}
PROBE_PAIRS: dict[str, dict[str, str]] = {
    "t2p5_t5": {"low_mlp": "t2p5_eq", "low_attn": "t3_eq", "high": "t5_eq"},
    "t3_t5": {"low_mlp": "t3_eq", "low_attn": "t3_eq", "high": "t5_eq"},
    "t2p5_t4": {"low_mlp": "t2p5_eq", "low_attn": "t3_eq", "high": "t4_eq"},
}
# Calibrated FITQ 2.0-dev Gaussian-sigma clipped rotated stand-in probe specs: name -> (qmax, clip_sigma)
PROBE_SPECS_20: dict[str, tuple[float, float]] = {
    "fq0p5_eq": (1.0, 2.68),   # realized Gaussian rel_mse ~ 0.5521 (matches fq0p5  = 0.55206)
    "fq0p75_eq": (1.0, 2.17),  # realized Gaussian rel_mse ~ 0.3865 (matches fq0p75 = 0.38617)
    "fq1_eq": (1.0, 1.82),     # realized Gaussian rel_mse ~ 0.2819 (matches fq1    = 0.28281)
    "fq1p25_eq": (1.0, 1.33),  # realized Gaussian rel_mse ~ 0.1936 (matches fq1p25 = 0.19335)
    "fq1p5_eq": (2.0, 2.57),   # realized Gaussian rel_mse ~ 0.1385 (matches fq1p5  = 0.13897)
    "fq1p75_eq": (2.0, 2.14),  # realized Gaussian rel_mse ~ 0.1004 (matches fq1p75 = 0.10022)
    "fq2_eq": (3.0, 2.74),     # realized Gaussian rel_mse ~ 0.0700 (matches fq2    = 0.06990)
    "fq2p5_eq": (4.0, 2.55),   # realized Gaussian rel_mse ~ 0.0355 (matches fq2p5  = 0.03554)
    "fq3_eq": (6.0, 2.75),     # realized Gaussian rel_mse ~ 0.0184 (matches fq3    = 0.01838)
    "fq3p5_eq": (10.0, 3.30),  # realized Gaussian rel_mse ~ 0.0092 (matches fq3p5  = 0.00919)
    "fq4_eq": (15.0, 3.47),    # realized Gaussian rel_mse ~ 0.0045 (matches fq4    = 0.00451)
    "fq4p5_eq": (22.0, 3.65),  # realized Gaussian rel_mse ~ 0.0023 (matches fq4p5  = 0.00231)
    "fq5_eq": (31.0, 3.62),    # realized Gaussian rel_mse ~ 0.00116 (matches fq5   = 0.00116)
    "fq5p5_eq": (45.0, 3.24),  # realized Gaussian rel_mse ~ 0.00060 (matches fq5p5 = 0.00060)
    "fq6_eq": (66.0, 3.87),    # realized Gaussian rel_mse ~ 0.00030 (matches fq6   = 0.00030)
}
PROBE_PAIRS_20: dict[str, dict[str, str]] = {
    "t2p5_t5": {"low_mlp": "fq2p5_eq", "low_attn": "fq3_eq", "high": "fq5_eq"},
    "t3_t5": {"low_mlp": "fq3_eq", "low_attn": "fq3_eq", "high": "fq5_eq"},
    "t2p5_t4": {"low_mlp": "fq2p5_eq", "low_attn": "fq3_eq", "high": "fq4_eq"},
    "fq3_fq5": {
        "low_experts": "fq3_eq", "high_experts": "fq5_eq",
        "low_mlp": "fq2p5_eq", "high_mlp": "fq5_eq",
        "low_attn": "fq4_eq", "high_attn": "fq6_eq",
    },
    "fq2_fq4": {
        "low_mlp": "fq2_eq", "high_mlp": "fq4_eq",
        "low_attn": "fq3_eq", "high_attn": "fq5_eq",
    },
    "fq1_fq2p5": {
        "low_experts": "fq1_eq", "high_experts": "fq2p5_eq",
        "low_mlp": "fq1_eq", "high_mlp": "fq3_eq",
        "low_attn": "fq3_eq", "high_attn": "fq5_eq",
    },
    "fq0p5_fq1p75": {
        "low_experts": "fq0p5_eq", "high_experts": "fq1p75_eq",
        "low_mlp": "fq0p75_eq", "high_mlp": "fq2_eq",
        "low_attn": "fq2p5_eq", "high_attn": "fq4_eq",
    },
    "fq2_fq5": {"low_mlp": "fq2_eq", "low_attn": "fq3_eq", "high": "fq5_eq"},
    "fq2p5_fq5": {"low_mlp": "fq2p5_eq", "low_attn": "fq3_eq", "high": "fq5_eq"},
    "fq2p5_fq4": {"low_mlp": "fq2p5_eq", "low_attn": "fq3_eq", "high": "fq4_eq"},
}
DEFAULT_PROBE_PAIR = "t2p5_t5"

_WIDTH_TO_SPEC_10: dict[str, str] = {
    "2": "t2_eq", "2.5": "t2p5_eq", "3": "t3_eq", "3.5": "t3p5_eq",
    "4": "t4_eq", "t5": "t5_eq", "t6": "t6_eq",
}
_SPEC_TO_WIDTH_10: dict[str, str] = {v: k for k, v in _WIDTH_TO_SPEC_10.items()}

GAMMA_DEFAULT = 0.50
GAMMA_MIN = 0.25
GAMMA_MAX = 1.35

# Calibrated LDLQ + FP32 row-scale refit scaling for lm_head stand-in probes (0 extra runtime):
# un-LDLQ rotated RTN overpredicts real FITQ 2.0 fq6-vs-plain8 lm_head delta KL by ~2x; frozen 1.0 stays 1.0x.
HEAD_STANDIN_CALIB_10 = 1.0
HEAD_STANDIN_CALIB_20 = 0.5


def calibrate_head_curve_point(
    kl_plain6: float,
    kl_plain8: float,
    *,
    head_ratio: float,
    fmt: str = "1.0",
) -> dict[str, float]:
    """Calibrate ``lm_head`` ``{t6|fq6, 8}`` KL curve from rotated plain-6 / plain-8 stand-in KL means."""
    if fmt == "2.0-dev":
        hi_key = "fq6"
        calib = HEAD_STANDIN_CALIB_20
    elif fmt == "1.0":
        hi_key = "t6"
        calib = HEAD_STANDIN_CALIB_10
    else:
        raise ValueError(f"unsupported FITQ format {fmt!r}; expected '1.0' or '2.0-dev'")
    kl_p8 = max(0.0, float(kl_plain8)) * calib
    kl_hi = max(max(0.0, float(kl_plain6)) * float(head_ratio) * calib, kl_p8)
    return {hi_key: round(kl_hi, 10), "8": round(kl_p8, 10)}

ROLE_GROUPS_2PT: tuple[str, ...] = ("attn", "mlp", "experts_down", "experts_gate_up")

_WIDTH_SORT_ORDER: dict[str, float] = {
    "fq0p5": 0.5, "fq0p75": 0.75, "fq1": 1.0, "fq1p25": 1.25, "fq1p5": 1.5, "fq1p75": 1.75,
    "fq2": 2.0, "fq2p5": 2.5, "fq3": 3.0, "fq3p5": 3.5, "fq4": 4.0, "fq4p5": 4.5, "fq5": 5.0, "fq5p5": 5.5, "fq6": 6.0,
    "2": 2.0, "2.5": 2.5, "3": 3.0, "3.5": 3.5, "4": 4.0, "t5": 5.0, "t6": 6.0, "8": 8.0,
}


@functools.lru_cache(maxsize=2)
def _load_fitq20_width_mse() -> tuple[tuple[str, ...], dict[str, float]]:
    p = Path(__file__).resolve().parent / "presets" / "codes_fitq20.json"
    codes = json.loads(p.read_text(encoding="utf-8")).get("codes") or {}
    order: list[str] = []
    mse_map: dict[str, float] = {}
    for rk, entry in sorted(codes.items(), key=lambda kv: float(kv[0])):
        code = str(entry["code"])
        w_key = "8" if code == "plain8" else code
        order.append(w_key)
        mse_map[w_key] = float(entry["mse_1x_measured"]["gauss"])
    return tuple(order), mse_map


def width_mse_map(fmt: str = "1.0") -> dict[str, float]:
    """Return normalized Gaussian MSE lookup map for FITQ ``1.0`` or ``2.0-dev``."""
    if fmt == "1.0":
        return dict(WIDTH_MSE)
    if fmt == "2.0-dev":
        return dict(_load_fitq20_width_mse()[1])
    raise ValueError(f"unsupported FITQ format {fmt!r}; expected '1.0' or '2.0-dev'")


def width_order_for(fmt: str = "1.0") -> tuple[str, ...]:
    """Return canonical ordered width keys for FITQ ``1.0`` or ``2.0-dev``."""
    if fmt == "1.0":
        return WIDTH_ORDER
    if fmt == "2.0-dev":
        return _load_fitq20_width_mse()[0]
    raise ValueError(f"unsupported FITQ format {fmt!r}; expected '1.0' or '2.0-dev'")


def probe_points_for(probe_pair: str = DEFAULT_PROBE_PAIR, *, fmt: str = "1.0") -> dict[str, str]:
    """Return ``{'low_mlp': ..., 'low_attn': ..., 'high': ...}`` probe spec names for ``probe_pair`` and ``fmt``."""
    if fmt == "2.0-dev":
        pair = PROBE_PAIRS_20.get(probe_pair)
        if pair is None:
            raise ValueError(f"unknown probe_pair {probe_pair!r} for format '2.0-dev'; expected one of {tuple(PROBE_PAIRS_20)}")
        return dict(pair)
    if fmt == "1.0":
        pair = PROBE_PAIRS.get(probe_pair)
        if pair is None:
            raise ValueError(f"unknown probe_pair {probe_pair!r}; expected one of {tuple(PROBE_PAIRS)}")
        return dict(pair)
    raise ValueError(f"unsupported FITQ format {fmt!r}; expected '1.0' or '2.0-dev'")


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
    rot_in_max: int | None = None,
    chunk_rows: int = 8192,
) -> list[tuple[torch.Tensor, float, float]]:
    """Fused multi-spec 2D rotated stand-in: runs forward RHT, stats, and norm ONCE across all ``specs``."""
    N, K = int(W2.shape[0]), int(W2.shape[1])
    orig_dtype, dev = W2.dtype, W2.device
    from fitq.format.hadamard import RHT
    Ui = RHT(K, seed, rot_in_max, device=dev) if (K >= 16 and K % 16 == 0) else None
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
    W2: torch.Tensor, bits: int = TRUNK_PROBE_BITS, seed: int = 0, *, rot_out: bool = True,
    rot_in_max: int | None = None, chunk_rows: int = 8192,
    qmax: float | None = None, clip_sigma: float | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Rotated-basis uniform stand-in quantization on 2D ``[N, K]`` (supports Gaussian-sigma clipping or amax RTN)."""
    eff_qmax = float(qmax) if qmax is not None else float((1 << (int(bits) - 1)) - 1)
    return _rotated_standin_2d_multi(
        W2, [(eff_qmax, clip_sigma)], seed=seed, rot_out=rot_out, rot_in_max=rot_in_max, chunk_rows=chunk_rows,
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
    rot_in_max: int | None = None,
    expert_batch: int = 32,
    compute_dev: torch.device | None = None,
    inplace: bool | str = False,
) -> list[tuple[torch.Tensor, float, float, list[float]]]:
    """Fused multi-spec batched 3D MoE rotated stand-in: runs sign RNG, forward RHT, and norm ONCE.

    ``inplace`` (single spec only): ``True`` writes the stand-in into ``W3`` chunk by chunk after each chunk's
    original values are read (no full-size output buffer); ``"auto"`` does so only when the full-size output would
    otherwise spill to CPU for lack of VRAM. The caller must be able to restore ``W3``.
    """
    E, N, K = int(W3.shape[0]), int(W3.shape[1]), int(W3.shape[2])
    orig_dtype, out_dev = W3.dtype, W3.device
    dev = compute_dev if (compute_dev is not None and compute_dev.type == "cuda") else out_dev
    # Validate env override up front before any allocations so invalid values fail loudly immediately.
    _parse_standin_expert_batch_env()
    use_rot_in, use_rot_out = (K >= 16 and K % 16 == 0), (bool(rot_out) and N >= 16 and N % 16 == 0)
    from fitq.format.hadamard import hadamard_matrix, pow2_block
    b_in, b_out = (pow2_block(K, rot_in_max) if use_rot_in else 1), (pow2_block(N, 128) if use_rot_out else 1)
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
    if inplace and M != 1:
        raise ValueError("_rotated_standin_3d_multi: inplace needs exactly one spec")
    write_inplace = bool(inplace is True or (inplace == "auto" and out_dev.type == "cuda" and out_storage_dev.type == "cpu"))
    if write_inplace:
        out_storage_dev = out_dev
        outs = [W3]
    else:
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
    W3: torch.Tensor, bits: int = TRUNK_PROBE_BITS, seed: int = 0, *, rot_out: bool = True,
    rot_in_max: int | None = None, expert_batch: int = 32,
    compute_dev: torch.device | None = None, qmax: float | None = None, clip_sigma: float | None = None,
) -> tuple[torch.Tensor, float, float, list[float]]:
    """Batched 3D MoE rotated-basis stand-in quantization with single-sync per-expert error reduction."""
    eff_qmax = float(qmax) if qmax is not None else float((1 << (int(bits) - 1)) - 1)
    return _rotated_standin_3d_multi(
        W3, [(eff_qmax, clip_sigma)], seed=seed, rot_out=rot_out, rot_in_max=rot_in_max,
        expert_batch=expert_batch, compute_dev=compute_dev,
    )[0]


def _rotated_standin_multi_detail(
    W: torch.Tensor,
    specs: list[tuple[float, float | None]],
    seed: int = 0,
    *,
    rot_out: bool = True,
    rot_in_max: int | None = None,
    chunk_rows: int = 8192,
    expert_batch: int = 32,
    compute_dev: torch.device | None = None,
) -> list[tuple[torch.Tensor, float, float, list[float] | None]]:
    """Fused multi-spec stand-in quantization sharing forward RHT + sign RNG across ``specs``."""
    if W.ndim == 3:
        return [
            (q3, er, nr, pe)
            for q3, er, nr, pe in _rotated_standin_3d_multi(
                W, specs, seed=seed, rot_out=rot_out, rot_in_max=rot_in_max,
                expert_batch=expert_batch, compute_dev=compute_dev,
            )
        ]
    if W.ndim == 2:
        return [
            (q2, er, nr, None)
            for q2, er, nr in _rotated_standin_2d_multi(
                W, specs, seed=seed, rot_out=rot_out, rot_in_max=rot_in_max, chunk_rows=chunk_rows,
            )
        ]
    return [(W.clone(), 0.0, 0.0, None) for _ in specs]


def _rotated_standin_detail(
    W: torch.Tensor, bits: int = TRUNK_PROBE_BITS, seed: int = 0, *, rot_out: bool = True,
    rot_in_max: int | None = None, chunk_rows: int = 8192,
    expert_batch: int = 32, compute_dev: torch.device | None = None,
    qmax: float | None = None, clip_sigma: float | None = None,
) -> tuple[torch.Tensor, float, float, list[float] | None]:
    if W.ndim == 3:
        return _rotated_standin_3d(
            W, bits=bits, seed=seed, rot_out=rot_out, rot_in_max=rot_in_max, expert_batch=expert_batch,
            compute_dev=compute_dev, qmax=qmax, clip_sigma=clip_sigma,
        )
    if W.ndim == 2:
        q2, err_sq, norm_sq = _rotated_standin_2d(
            W, bits=bits, seed=seed, rot_out=rot_out, rot_in_max=rot_in_max, chunk_rows=chunk_rows,
            qmax=qmax, clip_sigma=clip_sigma,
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


def select_probe_pair_for_budget(target_bpw: float | None, *, fmt: str = "1.0") -> str:
    """Select budget-matched 2-point probe bracket for ``fmt`` (preserves ``t2p5_t5`` unchanged on FITQ 1.0)."""
    if fmt == "1.0":
        return DEFAULT_PROBE_PAIR
    if fmt != "2.0-dev":
        raise ValueError(f"unsupported FITQ format {fmt!r}; expected '1.0' or '2.0-dev'")
    if target_bpw is None or not math.isfinite(float(target_bpw)):
        return "fq2_fq4"
    b = float(target_bpw)
    if b >= 3.75:
        return "fq3_fq5"
    if b >= 2.50:
        return "fq2_fq4"
    if b > 1.50:
        return "fq1_fq2p5"
    return "fq0p5_fq1p75"


def standin_spec_for_width(width_key: str, *, fmt: str = "1.0") -> tuple[str, float, float]:
    """Return calibrated rotated stand-in ``(spec_name, qmax, clip_sigma)`` for any canonical width key."""
    wk = str(width_key).strip()
    if fmt == "2.0-dev":
        sname = wk if wk.endswith("_eq") else f"{wk}_eq"
        if sname not in PROBE_SPECS_20:
            raise ValueError(f"no 2.0-dev stand-in probe spec for width {width_key!r}")
        qm, cs = PROBE_SPECS_20[sname]
        return sname, qm, cs
    if fmt == "1.0":
        sname = wk if wk.endswith("_eq") else _WIDTH_TO_SPEC_10.get(wk)
        if sname is None or sname not in PROBE_SPECS:
            raise ValueError(f"no 1.0 stand-in probe spec for width {width_key!r}")
        qm, cs = PROBE_SPECS[sname]
        return sname, qm, cs
    raise ValueError(f"unsupported FITQ format {fmt!r}; expected '1.0' or '2.0-dev'")


def probe_spec_to_width(spec_name: str, *, fmt: str = "1.0") -> str | None:
    """Map a stand-in probe spec name (e.g. ``'fq1_eq'``, ``'t2p5_eq'``) to its canonical width key."""
    s = str(spec_name).strip()
    if fmt == "2.0-dev":
        w = s[:-3] if s.endswith("_eq") else s
        return w if w in _WIDTH_SORT_ORDER else None
    if s in _SPEC_TO_WIDTH_10:
        return _SPEC_TO_WIDTH_10[s]
    return s if s in _WIDTH_TO_SPEC_10 else None


def _probe_spec_name_from_points(role: str, pt: str, pair: dict[str, str]) -> str:
    r = str(role).lower()
    if pt == "lo":
        if r == "experts":
            return pair.get("low_experts") or pair["low_mlp"]
        if r in ("mlp", "mlp_up", "mlp_down"):
            return pair["low_mlp"]
        return pair["low_attn"]
    if pt == "hi":
        if r == "experts":
            return pair.get("high_experts") or pair.get("high_mlp") or pair["high"]
        if r in ("mlp", "mlp_up", "mlp_down"):
            return pair.get("high_mlp") or pair["high"]
        return pair.get("high_attn") or pair["high"]
    raise ValueError(f"unknown probe tag {pt!r}; expected 'lo' or 'hi'")


def low_probe_width_for_unit(
    role: str,
    probe_points: dict[str, str] | None = None,
    *,
    probe_pair: str | None = None,
    fmt: str = "1.0",
) -> tuple[str | None, float | None]:
    """Return ``(low_width_key, low_bits)`` actually probed for ``role`` in a 2-point sensitivity run."""
    pair = dict(probe_points) if isinstance(probe_points, dict) and probe_points else None
    if pair is None and probe_pair:
        try:
            pair = probe_points_for(str(probe_pair), fmt=fmt)
        except ValueError:
            return None, None
    if not pair or "low_mlp" not in pair or "low_attn" not in pair:
        return None, None
    sname = _probe_spec_name_from_points(role, "lo", pair)
    w_key = probe_spec_to_width(sname, fmt=fmt)
    if w_key is None or w_key not in _WIDTH_SORT_ORDER:
        return None, None
    return w_key, float(_WIDTH_SORT_ORDER[w_key])


def patch_curve_with_measured_lowbit(
    curve: dict[str, float],
    width_key: str,
    measured_kl: float,
    low_probe_width: str | None,
    *,
    fmt: str = "1.0",
) -> dict[str, float]:
    """Replace blind extrapolation below ``low_probe_width`` with a directly measured low-bit KL point."""
    kl_m = float(measured_kl)
    if not math.isfinite(kl_m) or kl_m < 0.0:
        raise ValueError(f"measured_kl must be finite and >= 0, got {measured_kl!r}")
    w_order = width_order_for(fmt)
    w_mse = width_mse_map(fmt)
    if width_key not in w_mse:
        raise ValueError(f"unknown width {width_key!r} for format {fmt!r}")

    out = {w: float(curve.get(w, 0.0)) for w in w_order}
    b_meas = _WIDTH_SORT_ORDER[width_key]
    m_meas = float(w_mse[width_key])
    lp_w = low_probe_width if (low_probe_width in w_mse and _WIDTH_SORT_ORDER[low_probe_width] > b_meas) else None
    kl_lp = float(out[lp_w]) if lp_w is not None else 0.0
    m_lp = float(w_mse[lp_w]) if lp_w is not None else 0.0

    # Clamp measured low-bit KL >= low_probe KL to preserve monotonicity
    kl_eff = max(kl_m, kl_lp) if lp_w is not None else kl_m
    old_at_meas = float(out[width_key])
    out[width_key] = round(kl_eff, 10)

    # Interpolate linearly in MSE for widths strictly between width_key and low_probe_width
    if lp_w is not None and m_meas > m_lp + 1e-12:
        b_lp = _WIDTH_SORT_ORDER[lp_w]
        for w in w_order:
            bw = _WIDTH_SORT_ORDER[w]
            if b_meas < bw < b_lp:
                t = (float(w_mse[w]) - m_lp) / (m_meas - m_lp)
                out[w] = round(max(0.0, kl_lp + t * (kl_eff - kl_lp)), 10)

    # Extrapolate widths strictly narrower than width_key from the measured low-bit anchor
    for w in w_order:
        if _WIDTH_SORT_ORDER[w] < b_meas:
            scaled = kl_eff * (float(w_mse[w]) / max(m_meas, 1e-12))
            if kl_eff > old_at_meas:
                scaled = max(scaled, float(out[w]))
            out[w] = round(max(0.0, scaled), 10)

    # Enforce strict non-increasing monotonicity from narrowest to widest
    run = None
    for w in w_order:
        run = out[w] if run is None else min(run, out[w])
        out[w] = run
    return out


def _probe_spec_for_unit(
    role: str, pt: str, probe_pair: str = DEFAULT_PROBE_PAIR, *, fmt: str = "1.0",
) -> tuple[str, float, float]:
    """Resolve ``(spec_name, qmax, clip_sigma)`` for a unit role and 2-point probe tag ``'lo'`` or ``'hi'``."""
    pair = probe_points_for(probe_pair, fmt=fmt)
    name = _probe_spec_name_from_points(role, pt, pair)
    specs = PROBE_SPECS_20 if fmt == "2.0-dev" else PROBE_SPECS
    qmax, clip_sigma = specs[name]
    return name, qmax, clip_sigma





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


def _curve_from_probe(kl_probe: float, mse_probe: float | None = None, *, fmt: str = "1.0") -> dict[str, float]:
    kl_p = max(0.0, float(kl_probe))
    w_mse = width_mse_map(fmt)
    w_order = width_order_for(fmt)
    hi_key = "fq5" if fmt == "2.0-dev" else "t5"
    ref_mse = float(mse_probe) if (mse_probe is not None and mse_probe > 1e-12) else w_mse[hi_key]
    curve = {w: round(kl_p * (w_mse[w] / ref_mse), 10) for w in w_order}
    run = None
    for w in w_order:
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


def _curve_from_2pt(
    kl_lo: float, m_lo: float, kl_hi: float, m_hi: float, *, fmt: str = "1.0",
) -> tuple[dict[str, float], float]:
    """Reconstruct strictly convex floor-cancelled KL(w) across width order and diagnostic ``gamma``."""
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
    w_mse = width_mse_map(fmt)
    w_order = width_order_for(fmt)
    curve = {w: round(slope * w_mse[w], 10) for w in w_order}
    run = None
    for w in w_order:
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
    domain_curves: dict[str, dict[str, dict[str, float]]], all_uids: list[str], *,
    max_weight: float = 0.3, outlier_cap_mult: float = 2.5,
) -> dict[str, dict[str, float]]:
    """Combine median-normalized per-domain curves via ``max_weight*max + (1-max_weight)*mean`` with >=3-domain spike winsorization."""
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
        d: _median_pos([
            float(c.get("4", c.get("fq4", c.get("t6", c.get("fq6", 0.0)))))
            for uid, c in domain_curves[d].items()
            if uid != "head"
        ])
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
            if outlier_cap_mult > 0.0 and len(norm_vals) >= 3:
                med_v = _median_pos(norm_vals)
                if med_v > 0.0:
                    cap_v = float(outlier_cap_mult) * med_v
                    norm_vals = [min(v, cap_v) for v in norm_vals]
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
    fitq_fmt: str = "1.0",
    starts: int = 1,
) -> dict:
    """Assemble legacy 1-point ``fitq-sensitivity/1`` document from anchor maps, iso^2, and direct L0/L1 KL."""
    w_mse = width_mse_map(fitq_fmt)
    default_hi_mse = w_mse["fq5" if fitq_fmt == "2.0-dev" else "t5"]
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
            group_names=("attn", "mlp"), group_fn=_sublayer_of_uid, default_mse=default_hi_mse,
        )
        layer_gains_by_domain[d] = lg
        dc = {um["uid"]: _curve_from_probe(*resolved[um["uid"]], fmt=fitq_fmt) for um in units_meta}
        if head_curve_by_domain and d in head_curve_by_domain:
            dc["head"] = {w: head_curve_by_domain[d][w] for w in _sorted_width_keys(head_curve_by_domain[d])}
        domain_curves[d] = dc

    doc: dict[str, Any] = {
        "format": sensitivity_format, "model": str(model_path),
        **({"fitq_format": fitq_fmt, "starts": int(starts)} if fitq_fmt == "2.0-dev" else {}),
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
    fitq_fmt: str = "1.0",
    starts: int = 1,
) -> dict:
    """Assemble floor-cancelling 2-point FP32 ``fitq-sensitivity/1`` document with role-separated anchor streams."""
    w_mse = width_mse_map(fitq_fmt)
    default_lo_mse = w_mse["fq2p5" if fitq_fmt == "2.0-dev" else "2.5"]
    default_hi_mse = w_mse["fq5" if fitq_fmt == "2.0-dev" else "t5"]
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
            group_names=ROLE_GROUPS_2PT, group_fn=_role_group_of_unit, default_mse=default_lo_mse,
            grp_share_override=grp_share, layer_ratio_override=layer_ratio,
        )
        res_hi, lg_hi = _resolve_probe_kls_for_domain(
            units_meta=units_meta, n_layers=n_layers, layer_regimes=layer_regimes,
            d_iso=d_iso_hi, d_l_iso=d_l_iso_hi,
            d_map_kl=probes["hi"]["layer_map_kl_by_domain"].get(d, {}),
            d_sub_raw=probes["hi"]["sublayer_map_kl_by_domain"].get(d, {}),
            d_direct_raw=probes["hi"]["direct_unit_kl_by_domain"].get(d, {}),
            group_names=ROLE_GROUPS_2PT, group_fn=_role_group_of_unit, default_mse=default_hi_mse,
            grp_share_override=grp_share, layer_ratio_override=layer_ratio,
        )
        layer_gains_by_domain[d] = lg_hi
        dc: dict[str, dict[str, float]] = {}
        for um in units_meta:
            uid = um["uid"]
            kl_lo, m_lo = res_lo[uid]
            kl_hi, m_hi = res_hi[uid]
            curve, gamma = _curve_from_2pt(kl_lo, m_lo, kl_hi, m_hi, fmt=fitq_fmt)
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
        **({"fitq_format": fitq_fmt, "starts": int(starts)} if fitq_fmt == "2.0-dev" else {}),
        "method": "rotated_standin_2pt_fp32_submapinterp",
        "activation_route": "fp32", "sensitivity_mode": "2pt-fp32",
        "probe_pair": str(probe_pair), "probe_points": probe_points_for(probe_pair, fmt=fitq_fmt),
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
    fitq_fmt = str(ref.get("fitq_format") or "1.0")
    starts = int(ref.get("starts") or 1)
    for s in shards[1:]:
        for k in ("model", "rows", "seq_len", "seed", "n_layers", "domains"):
            if s.get(k) != ref.get(k):
                raise AutoSensitivityError(f"--merge: shard mismatch on {k!r}: {s.get(k)!r} != {ref.get(k)!r}")
        if str(s.get("fitq_format") or "1.0") != fitq_fmt:
            raise AutoSensitivityError(f"--merge: shard mismatch on 'fitq_format': {s.get('fitq_format')!r} != {fitq_fmt!r}")
        if int(s.get("starts") or 1) != starts:
            raise AutoSensitivityError(f"--merge: shard mismatch on 'starts': {s.get('starts')!r} != {starts!r}")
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
            fitq_fmt=fitq_fmt, starts=starts,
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
        fitq_fmt=fitq_fmt, starts=starts,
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


def _is_tmpfs_path(path: Path | None) -> bool:
    """Return True if ``path`` resides on a RAM-backed tmpfs/ramfs mount (e.g. ``/dev/shm``)."""
    return _sens_io_is_tmpfs_path(path)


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



