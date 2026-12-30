# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Real-hardware ETA timing probe for FITQ 2.0 (``fitq plan ... --time-probe``).

Measures each active conversion stage directly on the user's real model and hardware inside a
temporary scratch directory (always deleted in ``finally:``), then scales transparently to the
full conversion plan:
  1. ``ingest``      — mini-calib cache prep (``probe_rows`` rows, default 4)
  2. ``sensitivity`` — 1-bwd Hutchinson-Fisher on ``probe_rows`` rows (``probes=2``, 1 device),
                       scaled to ``(target_rows, target_probes, n_gpus, personal_passes)``
  3. ``hout``        — real ``fitq.convert.hout`` (``--experts off --sums split``), skipped on MoE
                       ``--fast-conversion`` and bounded cleanly on large models
  4. ``convert``     — real ``fitq.convert.driver --layers 0`` capturing real capture + dense round
                       (with real CPU-vs-GPU Cholesky) + expert round + peak memory/warnings
  5. ``heal``        — opt-in (``--heal`` only): exact expected GPU ``q_bytes`` (excluding host
                       tables/vision/MTP) -> ``plan_vram_config`` (``resident|offload|stream``)
                       + real Layer-0 teacher & 2-step forward/backward micro-benchmark.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt_utils

from fitq.budget import automap
from fitq.cli_ux import DEFAULT_FORMAT
from fitq.convert.runtime.subprocess_orch import gpu_env as _gpu_env, subprocess_env as _subprocess_env
from fitq.convert.runtime.ux import format_duration
from fitq.probe import probe_hardware


class TimeProbeError(ValueError):
    """Hard refusal raised when ``--time-probe`` encounters invalid inputs or a failed stage."""


def _parse_int_flag(argv: list[str], flag: str, default: int | None = None) -> int | None:
    if flag in argv:
        idx = argv.index(flag)
        if idx + 1 < len(argv):
            try:
                return int(argv[idx + 1])
            except ValueError:
                return default
    return default


def _parse_str_flag(argv: list[str], flag: str, default: str | None = None) -> str | None:
    if flag in argv:
        idx = argv.index(flag)
        if idx + 1 < len(argv):
            return str(argv[idx + 1])
    return default


def _replace_or_append_flag(argv: list[str], flag: str, value: str) -> list[str]:
    out = list(argv)
    if flag in out:
        idx = out.index(flag)
        if idx + 1 < len(out):
            out[idx + 1] = value
            return out
    out.extend([flag, value])
    return out


def _strip_flags(
    argv: list[str],
    val_flags: tuple[str, ...] = (),
    bool_flags: tuple[str, ...] = (),
) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = str(argv[i])
        if tok in val_flags:
            i += 2
            continue
        if tok in bool_flags:
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _model_safetensors_gb(model_dir: Path) -> float:
    """Return total on-disk size (GB, base-10) of ``*.safetensors`` files in ``model_dir`` (stat-only)."""
    total_b = 0
    try:
        for p in model_dir.glob("*.safetensors"):
            if p.is_file():
                total_b += int(p.stat().st_size)
    except OSError:
        return 0.0
    return float(total_b) / 1e9


def _batch_per_row_factor(bs: int) -> float:
    """Sub-linear per-row cost factor at batch size ``bs`` (``1.0`` at ``bs=1``, amortizing kernel/weight floor)."""
    b = max(1, int(bs))
    return (1.0 + 0.35 * float(b - 1)) / float(b)


_SENS_START_RX = re.compile(
    r"\[fitq fisher_sens\]\s+\S+\s+start:\s+(\d+)\s+rows\s+x\s+(\d+)\s+tok,\s+(\d+)\s+chunks\s+"
    r"\(chunk_rows=(\d+),\s*fwd_bs=(\d+),\s*bwd_bs=(\d+),\s*A=(\d+),\s*P=(\d+)"
)
_SENS_CHUNK_RX = re.compile(
    r"\[fitq fisher_sens\]\s+\S+\s+chunk\s+(\d+)/(\d+)\s+\(rows\s+\d+\.\.\d+/\d+,\s*Sc=\d+\):\s+"
    r"fwd=([0-9.]+)s\s+head=([0-9.]+)s\s+bwd=([0-9.]+)s\s+elapsed=([0-9.]+)s"
)
_HOUT_FWD_RX = re.compile(
    r"hout:\s+forward\b[^\n]*?\(layer read\s+([0-9.]+)s,\s*rows\s+([0-9.]+)s,\s*files closed\s+([0-9.]+)s"
)
_HOUT_BWD_RX = re.compile(
    r"hout:\s+backward\b[^\n]*?\(layer read\s+([0-9.]+)s,\s*rows\s+([0-9.]+)s,\s*files closed\s+([0-9.]+)s,\s*"
    r"statistics \+ saved\s+([0-9.]+)s"
)
_HOUT_HEAD_RX = re.compile(r"hout:\s+(?:head gradient|MTP statistics)\b[^\n]*?\s([0-9.]+)s\b")


def parse_sensitivity_log(text: str) -> dict[str, Any]:
    """Parse chunk-level ``fwd``, ``head``, ``bwd``, and ``elapsed`` timings from ``fitq.budget.fisher_sens`` output."""
    out: dict[str, Any] = {
        "parsed": False,
        "n_chunks": 0,
        "fwd_s": 0.0,
        "head_s": 0.0,
        "bwd_s": 0.0,
        "elapsed_s": 0.0,
    }
    m_st = _SENS_START_RX.search(text)
    if m_st is not None:
        out["probe_rows"] = int(m_st.group(1))
        out["seq_len"] = int(m_st.group(2))
        out["planned_chunks"] = int(m_st.group(3))
        out["chunk_rows"] = int(m_st.group(4))
        out["fwd_bs"] = int(m_st.group(5))
        out["bwd_bs"] = int(m_st.group(6))
        out["n_apps"] = int(m_st.group(7))
        out["probes"] = int(m_st.group(8))
    chunks = list(_SENS_CHUNK_RX.finditer(text))
    if chunks:
        out["parsed"] = True
        out["n_chunks"] = len(chunks)
        out["fwd_s"] = sum(float(m.group(3)) for m in chunks)
        out["head_s"] = sum(float(m.group(4)) for m in chunks)
        out["bwd_s"] = sum(float(m.group(5)) for m in chunks)
        out["elapsed_s"] = max(float(m.group(6)) for m in chunks)
    return out


def project_sensitivity_eta(
    *, t_sens_s: float, probe_rows: int, probe_probes: int, target_rows: int, target_probes: int,
    n_gpus: int, n_sens_passes: int, is_moe: bool, is_cuda: bool, seq_len: int, n_apps: int,
    hidden_size: int, model_weight_gb: float, host_ram_avail_gib: float | None = None,
    sensitivity_method: str = "fisher", parsed_log: dict[str, Any] | None = None,
    measured_fwd_read_s: float | None = None,
) -> dict[str, Any]:
    """Project full ``fisher_sens`` wall time separating startup, per-chunk weight/stand-in I/O, and per-row compute."""
    eff_gpus = max(1, int(n_gpus))
    gpu_eff = (1.0 + 0.88 * float(eff_gpus - 1)) if eff_gpus > 1 else 1.0
    hybrid_mult = 1.15 if sensitivity_method == "hybrid" else 1.0
    p_rows, p_probes = max(1, int(probe_rows)), max(1, int(probe_probes))
    t_rows, t_probes, passes = max(1, int(target_rows)), max(1, int(target_probes)), max(1, int(n_sens_passes))

    shard_rows_actual = max(1, int(math.ceil(float(t_rows) / float(eff_gpus))))
    eff_shard_rows = float(t_rows) / gpu_eff
    row_scale_eff = eff_shard_rows / float(p_rows)

    base_chunk = 16 if (is_cuda and int(seq_len) >= 1024) else 8
    avail_b = float(host_ram_avail_gib if (host_ram_avail_gib is not None and host_ram_avail_gib > 0) else 64.0) * float(1 << 30)
    per_row_act_b = max(1.0, float(max(1, n_apps)) * float(max(1, seq_len)) * float(max(1, hidden_size)) * 2.0)
    max_ram_rows = max(1, int((avail_b / float(eff_gpus)) * 0.35 // per_row_act_b))
    target_chunk_rows = max(1, min(shard_rows_actual, base_chunk, max_ram_rows))
    n_chunks_target = max(1, int(math.ceil(float(shard_rows_actual) / float(target_chunk_rows))))

    # fisher_sens backward keeps all weights frozen (dx-only autograd, zero dW):
    # each probe adds ~0.95x forward (MoE) or ~1.0x forward (Dense) on top of 1x recompute (+ expert scoring on MoE).
    bwd_to_fwd_p = (1.5 + 0.95 * float(p_probes)) if is_moe else (1.0 + 1.0 * float(p_probes))
    bwd_to_fwd_t = (1.5 + 0.95 * float(t_probes)) if is_moe else (1.0 + 1.0 * float(t_probes))
    bwd_probe_scale = bwd_to_fwd_t / max(1e-6, bwd_to_fwd_p)

    has_parsed = bool(parsed_log and parsed_log.get("parsed"))
    fwd_compute_out = 0.0
    if has_parsed:
        assert parsed_log is not None
        n_chunks_probe = max(1, int(parsed_log.get("n_chunks") or 1))
        t_fwd = max(0.0, float(parsed_log.get("fwd_s") or 0.0))
        t_head = max(0.0, float(parsed_log.get("head_s") or 0.0))
        t_bwd = max(0.0, float(parsed_log.get("bwd_s") or 0.0))
        t_el = max(t_fwd + t_head + t_bwd, float(parsed_log.get("elapsed_s") or 0.0))
        t_startup = max(0.0, float(t_sens_s) - t_el)

        if measured_fwd_read_s is not None and measured_fwd_read_s > 0.0:
            t_fwd_read = min(0.75 * t_fwd, float(measured_fwd_read_s) * float(n_chunks_probe))
        elif model_weight_gb >= 0.1:
            t_fwd_read = min(0.70 * t_fwd, (float(model_weight_gb) / 3.0) * float(n_chunks_probe))
        else:
            t_fwd_read = 0.0
        t_fwd_jit = min(0.25 * max(0.0, t_fwd - t_fwd_read), 3.0) if (is_cuda and model_weight_gb >= 1.0 and n_apps > 4) else 0.0
        t_fwd_compute = max(0.0, t_fwd - t_fwd_read - t_fwd_jit)
        fwd_compute_out = t_fwd_compute

        t_bwd_compute = (
            min(max(0.0, t_bwd - t_fwd_read), t_fwd_compute * bwd_to_fwd_p)
            if t_fwd_compute > 1e-6 else max(0.0, t_bwd - t_fwd_read)
        )
        t_bwd_fixed = max(0.0, t_bwd - t_bwd_compute)
        chunk_scale = float(n_chunks_target) / float(n_chunks_probe)
        chunk_fixed_mult = (1.0 + 0.85 * (chunk_scale - 1.0)) if chunk_scale >= 1.0 else chunk_scale
        fixed_proj = t_startup + t_fwd_jit + (t_fwd_read + t_bwd_fixed) * chunk_fixed_mult
        compute_proj = (
            t_fwd_compute * row_scale_eff
            + t_head * row_scale_eff * (float(t_probes) / float(p_probes))
            + t_bwd_compute * row_scale_eff * bwd_probe_scale
        )
    else:
        if model_weight_gb < 0.1:
            t_startup, t_chunk_fixed, t_compute = 0.0, 0.0, float(t_sens_s)
        else:
            t_startup = min(0.10 * float(t_sens_s), 20.0)
            t_body = max(0.0, float(t_sens_s) - t_startup)
            t_io_ref = (2.0 * float(measured_fwd_read_s)) if (measured_fwd_read_s and measured_fwd_read_s > 0.0) else (float(model_weight_gb) / 1.5)
            t_chunk_fixed = min(0.75 * t_body, max(t_io_ref, 2.5 * float(model_weight_gb)))
            t_compute = max(0.0, t_body - t_chunk_fixed)
        chunk_scale = float(n_chunks_target)
        chunk_fixed_mult = (1.0 + 0.85 * (chunk_scale - 1.0)) if chunk_scale >= 1.0 else chunk_scale
        eff_probe_scale = 0.22 + 0.78 * bwd_probe_scale
        fixed_proj = t_startup + t_chunk_fixed * chunk_fixed_mult
        compute_proj = t_compute * row_scale_eff * eff_probe_scale

    mult_p = float(passes) * hybrid_mult
    est_s = max(0.01, (fixed_proj + compute_proj) * mult_p)
    fwd_bs_obs = int(parsed_log.get("fwd_bs") or 1) if parsed_log else 1
    return {
        "estimated_s": est_s, "scale_factor": est_s / max(1e-6, float(t_sens_s)),
        "n_chunks_target": n_chunks_target, "target_chunk_rows": target_chunk_rows,
        "fixed_proj_s": fixed_proj * mult_p, "compute_proj_s": compute_proj * mult_p,
        "fwd_compute_s": fwd_compute_out, "fwd_bs": max(1, fwd_bs_obs), "used_log_decomposition": has_parsed,
    }


def parse_hout_log(text: str) -> dict[str, Any]:
    """Parse per-layer ``layer read``, ``rows``, ``files closed``, and ``statistics + saved`` timers from ``hout`` logs."""
    fwd_reads, fwd_rows, bwd_reads, bwd_rows, save_times, head_times = [], [], [], [], [], []
    for m in _HOUT_FWD_RX.finditer(text):
        fwd_reads.append(float(m.group(1))); fwd_rows.append(float(m.group(2))); save_times.append(float(m.group(3)))
    for m in _HOUT_BWD_RX.finditer(text):
        bwd_reads.append(float(m.group(1))); bwd_rows.append(float(m.group(2)))
        save_times.append(float(m.group(3)) + float(m.group(4)))
    for m in _HOUT_HEAD_RX.finditer(text):
        head_times.append(float(m.group(1)))

    jit_fwd = max(0.0, fwd_rows[0] - 1.5 * sorted(fwd_rows)[len(fwd_rows) // 2]) if len(fwd_rows) >= 4 else 0.0
    jit_bwd = max(0.0, bwd_rows[0] - 1.5 * sorted(bwd_rows)[len(bwd_rows) // 2]) if len(bwd_rows) >= 4 else 0.0
    fwd_rows_warm = max(0.0, sum(fwd_rows) - jit_fwd)
    bwd_rows_warm = max(0.0, sum(bwd_rows) - jit_bwd)
    return {
        "parsed": bool(fwd_rows or bwd_rows), "n_fwd_steps": len(fwd_rows), "n_bwd_steps": len(bwd_rows),
        "fwd_layer_read_s": sum(fwd_reads), "bwd_layer_read_s": sum(bwd_reads),
        "layer_read_s": sum(fwd_reads) + sum(bwd_reads), "fwd_rows_warm_s": fwd_rows_warm,
        "bwd_rows_warm_s": bwd_rows_warm, "rows_warm_s": fwd_rows_warm + bwd_rows_warm,
        "jit_s": jit_fwd + jit_bwd, "save_s": sum(save_times), "head_s": sum(head_times),
    }


def project_hout_eta(
    *, t_hout_s: float, probe_hout_rows: int, target_hout_rows: int, n_gpus: int, n_layers: int,
    seq_len: int, hidden_size: int, model_weight_gb: float, row_chunk_flag: str = "auto",
    n_waves: int = 1, host_ram_avail_gib: float | None = None, parsed_log: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Project full two-sided ``hout`` wall time separating startup/JIT, chunk-amortized layer reads, and per-row work."""
    eff_gpus, eff_waves = max(1, int(n_gpus)), max(1, int(n_waves))
    p_rows, t_rows = max(1, int(probe_hout_rows)), max(1, int(target_hout_rows))
    hout_gpu_eff = (1.0 + 0.88 * float(eff_gpus - 1)) if eff_gpus > 1 else 1.0
    hout_row_scale = float(t_rows) / float(p_rows)

    shard_rows = max(1.0, float(t_rows) / float(eff_waves * eff_gpus))
    rc_s = str(row_chunk_flag or "auto").strip().lower()
    if rc_s == "off":
        n_chunks_per_wave = 1
    elif rc_s.isdigit() and int(rc_s) >= 1:
        n_chunks_per_wave = max(1, int(math.ceil(shard_rows / float(int(rc_s)))))
    else:
        avail_b = float(host_ram_avail_gib if (host_ram_avail_gib is not None and host_ram_avail_gib > 0) else 64.0) * float(1 << 30)
        budget_b = 0.25 * avail_b / float(eff_gpus)
        per_row_b = max(1.0, float(max(1, n_layers) + 3) * float(max(1, hidden_size)) * float(max(1, seq_len)) * 2.0)
        chunk_r = max(1, min(int(math.ceil(shard_rows)), int(budget_b // per_row_b)))
        n_chunks_per_wave = max(1, int(math.ceil(shard_rows / float(chunk_r))))

    n_chunks_total = max(1, eff_waves * n_chunks_per_wave)
    io_contention = (1.0 + 0.05 * float(eff_gpus - 1)) if eff_gpus > 1 else 1.0
    has_parsed = bool(parsed_log and parsed_log.get("parsed"))
    if has_parsed:
        assert parsed_log is not None
        t_layer_read, t_save = float(parsed_log["layer_read_s"]), float(parsed_log["save_s"])
        t_rows_warm, t_jit, t_head = float(parsed_log["rows_warm_s"]), float(parsed_log["jit_s"]), float(parsed_log["head_s"])
        t_startup = max(0.0, float(t_hout_s) - (t_layer_read + t_save + t_rows_warm + t_jit + t_head))
        fixed_proj = (t_startup + t_jit) * float(eff_waves) + (t_layer_read + t_save) * float(n_chunks_total) * io_contention
        rows_proj = (t_rows_warm + t_head) * (hout_row_scale / hout_gpu_eff)
    elif model_weight_gb < 0.1:
        fixed_proj = 0.0
        rows_proj = float(t_hout_s) * (hout_row_scale / hout_gpu_eff)
    else:
        t_startup = min(0.15 * float(t_hout_s), 10.0)
        t_io = min(0.50 * max(0.0, float(t_hout_s) - t_startup), 2.0 * float(model_weight_gb) / 4.0)
        t_rows_est = max(0.0, float(t_hout_s) - t_startup - t_io)
        fixed_proj = t_startup * float(eff_waves) + t_io * float(n_chunks_total) * io_contention
        rows_proj = t_rows_est * (hout_row_scale / hout_gpu_eff)

    est_s = max(0.01, fixed_proj + rows_proj)
    return {
        "estimated_s": est_s, "scale_factor": est_s / max(1e-6, float(t_hout_s)),
        "n_chunks_total": n_chunks_total, "fixed_proj_s": fixed_proj, "rows_proj_s": rows_proj,
        "used_log_decomposition": has_parsed,
    }


def compute_widthmap_layer_cost_ratios(
    info: dict[str, Any], width_map: dict[str, Any] | None = None, *,
    uniform_bits: int | float | None = None, effort: str = "1x", moe_keep: int = 512,
    cpu_plain8_probe: bool = False,
) -> dict[str, float]:
    """Compute full-model / Layer-0 trellis encoding cost ratios from planned ``width_map`` & code geometry."""
    from fitq.budget import rules
    from fitq.convert.widthmap import MOE_KEEP_CODES

    n_layers = max(1, int(info.get("n_layers") or 1))
    units = info.get("units") or ()
    if not units:
        return {"dense_layer_mult": float(n_layers), "expert_layer_mult": float(n_layers), "head_to_l0_dense": 0.0}

    codes_tbl = (rules._load_codes_preset("codes_fitq20.json") or {}).get("codes") or {}
    code_geom: dict[str, tuple[int, int, int]] = {}
    for ent in codes_tbl.values():
        cname = str(ent.get("code") or "")
        if cname and cname != "plain8":
            geom, effs = ent.get("geometry") or {}, ent.get("efforts_keep") or {}
            k_1x = max(1, int(effs.get("1x") or ent.get("e1_keep") or 1024))
            code_geom[cname] = (max(1, int(geom.get("V") or 4)), k_1x, max(1, int(effs.get("fast") or max(1, k_1x // 2))))

    groups = (width_map or {}).get("groups") if isinstance(width_map, dict) else {}
    if not isinstance(groups, dict):
        groups = {}
    use_fast, mk = (str(effort or "1x").strip().lower() == "fast"), max(0, int(moe_keep))

    def _unit_rel_cost(w_raw: str | None, *, is_expert: bool) -> float:
        w_norm = str(w_raw or "").strip().lower()
        if w_norm in ("exact", "plain8", "int8", "int8row", "8") or cpu_plain8_probe:
            return 0.03
        cname = rules.SENS_WIDTH_ALIAS.get(w_norm, w_norm)
        if cname == "8":
            return 0.03
        geom_entry = code_geom.get(cname)
        if geom_entry is None:
            return 1.0
        v_dim, k_1x, k_fast = geom_entry
        eff_keep = k_fast if use_fast else k_1x
        if is_expert and cname in MOE_KEEP_CODES and mk > 0:
            eff_keep = min(eff_keep, mk)
        return (float(eff_keep) / 512.0) * (4.0 / float(v_dim))

    dense_by_l: dict[int, float] = {}
    expert_by_l: dict[int, float] = {}
    lm_head_cost = 0.0
    for u in units:
        role = str(getattr(u, "role", ""))
        numel = int(getattr(u, "numel", 0))
        if role in ("table", "table_const", "vision", "mtp", "embed") or numel <= 0:
            continue
        w = next((str(groups[k]).strip().lower() for k in (getattr(u, "keys", ()) or ()) if k in groups), None)
        if w is None and uniform_bits is not None:
            w = "8" if float(uniform_bits) >= 8.0 else f"fq{float(uniform_bits):g}".replace(".", "p")
        is_exp = bool(getattr(u, "is_expert", False))
        cost = float(numel) * _unit_rel_cost(w, is_expert=is_exp)
        if role == "lm_head":
            lm_head_cost += cost
            continue
        li = int(getattr(u, "layer", -1))
        if li >= 0:
            tgt = expert_by_l if is_exp else dense_by_l
            tgt[li] = tgt.get(li, 0.0) + cost

    l0_dense, l0_exp = dense_by_l.get(0, 0.0), expert_by_l.get(0, 0.0)
    return {
        "dense_layer_mult": round(float((sum(dense_by_l.values()) / l0_dense) if l0_dense > 1e-9 else n_layers), 4),
        "expert_layer_mult": round(float((sum(expert_by_l.values()) / l0_exp) if l0_exp > 1e-9 else n_layers), 4),
        "head_to_l0_dense": round(float((lm_head_cost / l0_dense) if l0_dense > 1e-9 else 0.0), 4),
    }


def project_convert_eta(
    *, t_conv_s: float, cap_base_s: float, cap_hess_s: float, dense_round_s: float,
    expert_tap_s: float, expert_encode_s: float, quant_layer_s: float,
    convert_probe_rows: int, target_cap_rows: float, calib_bs: int, seq_len: int,
    n_layers: int, n_apps: int, n_gpus: int, is_moe: bool, is_looped: bool, is_cuda: bool,
    predicted_disk_gb: float, model_weight_gb: float, n_experts: int = 0, top_k: int = 1,
    dense_layer_mult: float | None = None, expert_layer_mult: float | None = None,
    head_to_l0_dense: float = 0.0, warm_fwd_row_per_layer_s: float | None = None,
    warm_fwd_ref_bs: int = 1, measured_layer_read_per_layer_s: float | None = None,
) -> dict[str, Any]:
    """Project full ``convert`` wall time with cold-JIT separation, batch scaling, and width-map beam cost ratios."""
    eff_gpus = max(1, int(n_gpus))
    looped_dense_1gpu = bool(is_looped and not is_moe)
    cap_gpu_eff = (1.0 + 0.85 * float(eff_gpus - 1)) if (eff_gpus > 1 and not looped_dense_1gpu) else 1.0
    round_gpu_eff = ((1.0 + 0.82 * float(eff_gpus - 1)) if is_moe else (1.0 + 0.65 * float(eff_gpus - 1))) if (eff_gpus > 1 and not looped_dense_1gpu) else 1.0

    assembly_io_s = (float(predicted_disk_gb) / 0.80) if float(predicted_disk_gb) >= 0.05 else 0.0
    cap_s = max(0.0, float(cap_base_s)) + max(0.0, float(cap_hess_s))
    expert_round_s = max(0.0, float(expert_tap_s)) + max(0.0, float(expert_encode_s))
    round_s = max(max(0.0, float(dense_round_s)) + expert_round_s, max(0.0, float(quant_layer_s)))
    if cap_s + round_s <= 1e-6:
        round_est_s = float(t_conv_s) * float(max(1, n_layers)) / round_gpu_eff
        conv_est = round_est_s + assembly_io_s
        return {
            "estimated_s": conv_est, "scale_factor": conv_est / max(1e-6, float(t_conv_s)),
            "projected_capture_s": 0.0, "projected_round_s": round_est_s, "other_s": 0.0,
            "assembly_io_s": assembly_io_s, "cap_cold_jit_s": 0.0,
            "dense_layer_mult": float(max(1, n_layers)), "expert_layer_mult": float(max(1, n_layers)),
        }

    p_rows, t_rows, c_bs = max(1, int(convert_probe_rows)), max(1.0, float(target_cap_rows)), max(1, int(calib_bs))
    probe_bs, target_bs = max(1, min(c_bs, p_rows)), max(1, min(c_bs, int(math.ceil(t_rows))))
    bs_ratio = _batch_per_row_factor(target_bs) / _batch_per_row_factor(probe_bs)

    # 1) Capture projection: separate one-time cold Layer-0 JIT/init and fixed per-layer capture.hessians
    raw_cap_per_row = (max(0.0, float(cap_base_s)) / float(p_rows)) * bs_ratio
    cap_cold_jit_s, warm_cap_per_row = 0.0, raw_cap_per_row
    if is_cuda and int(n_layers) > 4 and p_rows <= 4 and float(cap_base_s) > 0.0:
        if warm_fwd_row_per_layer_s is not None and warm_fwd_row_per_layer_s > 0.0:
            hook_mult = 1.65 if is_moe else 1.35
            ref_cap_per_row = float(warm_fwd_row_per_layer_s) * hook_mult * (_batch_per_row_factor(target_bs) / _batch_per_row_factor(max(1, int(warm_fwd_ref_bs))))
            if raw_cap_per_row > 1.5 * ref_cap_per_row:
                warm_cap_per_row = ref_cap_per_row
                cap_cold_jit_s = max(0.0, float(cap_base_s) - float(p_rows) * ref_cap_per_row / max(1e-6, bs_ratio))
        elif float(cap_base_s) > 0.5 and float(model_weight_gb) >= 1.0:
            cap_cold_jit_s = min(0.84 * float(cap_base_s), 2.5)
            warm_cap_per_row = (max(0.0, float(cap_base_s) - cap_cold_jit_s) / float(p_rows)) * bs_ratio

    cap_compute_est = warm_cap_per_row * t_rows * float(max(1, n_apps)) / cap_gpu_eff
    cap_hess_est = max(0.0, float(cap_hess_s)) * float(max(1, n_apps)) / cap_gpu_eff
    cap_io_est = (float(measured_layer_read_per_layer_s) * float(max(1, n_apps)) * 0.5) if (measured_layer_read_per_layer_s and measured_layer_read_per_layer_s > 0.0 and int(n_layers) > 4) else 0.0
    cap_est_s = cap_cold_jit_s + cap_compute_est + cap_hess_est + cap_io_est

    # 2) Rounding projection: exact width-map beam-cost ratios, row-scaled experts.tap, and srow_refit threshold
    d_mult = float(dense_layer_mult) if dense_layer_mult is not None else float(max(1, n_layers))
    e_mult = float(expert_layer_mult) if expert_layer_mult is not None else float(max(1, n_layers))
    dense_est = max(0.0, float(dense_round_s)) * d_mult / round_gpu_eff

    refit_mult = 1.0
    if is_moe and int(n_experts) > 0:
        probe_tok_e = float(p_rows * max(1, int(seq_len)) * max(1, int(top_k))) / float(int(n_experts))
        target_tok_e = float(t_rows * float(max(1, int(seq_len))) * float(max(1, int(top_k)))) / float(int(n_experts))
        if probe_tok_e < 2048.0 <= target_tok_e:
            refit_mult = 1.15
    expert_encode_est = max(0.0, float(expert_encode_s)) * e_mult * refit_mult / round_gpu_eff

    if float(expert_tap_s) > 0.0:
        tap_fixed = min(0.5 * float(expert_tap_s), 0.25)
        tap_var = max(0.0, float(expert_tap_s) - tap_fixed)
        expert_tap_est = (tap_fixed + tap_var * (t_rows / float(p_rows)) * bs_ratio) * float(max(1, n_layers)) / round_gpu_eff
    else:
        expert_tap_est = 0.0

    quant_rem_est = max(0.0, float(quant_layer_s) - max(0.0, float(dense_round_s)) - expert_round_s) * float(max(1, n_layers)) / round_gpu_eff
    ends_est = (max(0.0, float(dense_round_s)) * float(head_to_l0_dense) / max(1.0, min(2.0, round_gpu_eff))) if (int(n_layers) > 4 and float(model_weight_gb) >= 0.1 and float(head_to_l0_dense) > 0.0) else 0.0
    round_est_s = dense_est + expert_encode_est + expert_tap_est + quant_rem_est + ends_est

    other_s = max(0.0, float(t_conv_s) - cap_s - round_s)
    conv_est = cap_est_s + round_est_s + other_s + assembly_io_s
    return {
        "estimated_s": conv_est, "scale_factor": conv_est / max(1e-6, float(t_conv_s)),
        "projected_capture_s": cap_est_s, "projected_round_s": round_est_s, "other_s": other_s,
        "assembly_io_s": assembly_io_s, "cap_cold_jit_s": cap_cold_jit_s,
        "dense_layer_mult": d_mult, "expert_layer_mult": e_mult,
    }


def project_heal_eta(
    *, teacher_s_per_row_layer: float, step_layer0_s: float, val_fwd_layer0_s: float,
    micro_bs_probe: int, local_batch_rows: int, n_gpus: int, n_layers: int, n_apps: int,
    n_checkpointed_layers: int, ckpt_l0: bool, train_rows: int, val_rows: int, guard_rows: int,
    has_personal: bool, steps: int, eval_every: int, alpha_candidates: tuple[float, ...],
    has_table: bool = False, q_bytes_gib: float = 0.0, predicted_disk_gb: float = 0.0,
    model_weight_gb: float = 0.0, host_table_gb: float = 0.0, teacher_layer0_load_s: float = 0.0,
    healer_layer0_load_s: float = 0.0, ple_probe_row_s: float = 0.0, n_ple_layers: int = 0,
    hout_fwd_row_s: float | None = None, hout_fwd_layer_read_s: float | None = None,
) -> dict[str, float]:
    """Project full ``+0 B`` healing wall time (TeacherCache, DP training, validation, and model load/patch)."""
    eff_gpus, eff_layers = max(1, int(n_gpus)), max(1, int(n_layers))
    eff_apps = max(eff_layers, int(n_apps))
    teacher_gpu_eff = (1.0 + 0.90 * float(eff_gpus - 1)) if eff_gpus > 1 else 1.0
    teacher_rows = int(train_rows) + int(val_rows) + (int(guard_rows) if has_personal else 0)
    deep_model = eff_layers > 4
    io_contention = (1.0 + 0.12 * float(eff_gpus - 1)) if eff_gpus > 1 else 1.0

    # 1) TeacherCache: synchronous layer read+build + host-table lookup + full-trunk BF16 forward + cache save
    if hout_fwd_layer_read_s is not None and hout_fwd_layer_read_s > 0.0:
        t_load_s = float(hout_fwd_layer_read_s) * io_contention
    elif float(teacher_layer0_load_s) > 0.0:
        t_load_s = float(teacher_layer0_load_s) * float(eff_layers) * io_contention
    elif deep_model and float(model_weight_gb) >= 0.5:
        t_load_s = (float(model_weight_gb) / 0.80) * io_contention
    else:
        t_load_s = 0.0

    t_tcache_io_s = (0.12 * float(teacher_rows)) if (deep_model and float(model_weight_gb) >= 1.0) else 0.0
    l0_compute_s = float(teacher_s_per_row_layer) * float(eff_apps) * float(teacher_rows) * (1.45 if deep_model else 1.0) / teacher_gpu_eff
    if float(ple_probe_row_s) > 0.0 and int(n_ple_layers) > 0:
        t_ple_s = float(ple_probe_row_s) * float(int(n_ple_layers)) * float(teacher_rows) * io_contention / teacher_gpu_eff
    elif has_table and deep_model and float(host_table_gb) > 0.0:
        t_ple_s = float(host_table_gb) * (float(teacher_rows) / teacher_gpu_eff) * 0.30
    else:
        t_ple_s = 0.0
    teacher_l0_est = l0_compute_s + t_load_s + t_ple_s + t_tcache_io_s

    if hout_fwd_row_s is not None and hout_fwd_row_s > 0.0:
        teacher_hout_est = (float(hout_fwd_row_s) / (1.12 if has_table else 1.30)) * float(teacher_rows) / teacher_gpu_eff + t_load_s + t_tcache_io_s
        teacher_est_s = max(teacher_l0_est, teacher_hout_est)
    else:
        teacher_est_s = teacher_l0_est

    # 2) Training steps: full-trunk checkpoint recompute + vocab KL head + PLE lookup + AdamW + CPU grad sync
    f_ckpt, c0_f = float(n_checkpointed_layers) / float(eff_layers), (1.0 if ckpt_l0 else 0.0)
    ckpt_adj = (1.0 + 0.50 * f_ckpt) / (1.0 + 0.50 * c0_f)
    step_overhead_mult = (1.12 + (0.08 if has_table else 0.0) + (0.05 if eff_gpus > 1 else 0.0)) if deep_model else 1.0
    train_step_est_s = float(step_layer0_s) * float(eff_apps) * (float(max(1, local_batch_rows)) / float(max(1, micro_bs_probe))) * ckpt_adj * step_overhead_mult
    train_est_s = train_step_est_s * float(max(1, int(steps)))

    # 3) Validation passes: B0 + periodic evals + non-1.0 alpha damping candidates (alpha=1.0 is reused)
    eff_ev = max(1, int(eval_every))
    n_periodic = (int(steps) // eff_ev) + (1 if (int(steps) % eff_ev != 0) else 0)
    val_passes = 1 + max(1, n_periodic) + sum(1 for a in alpha_candidates if abs(float(a) - 1.0) >= 1e-9)
    val_total_rows = int(val_rows) + (int(guard_rows) if has_personal else 0)
    val_trunk_mult = (1.25 + (0.25 if has_table else 0.0)) if deep_model else 1.0
    val_est_s = (float(val_fwd_layer0_s) / float(max(1, micro_bs_probe))) * float(eff_apps) * float(val_total_rows) * float(val_passes) * val_trunk_mult / teacher_gpu_eff

    # 4) Healer checkpoint load/unpack + final +0 B FP32 s_row patch & SHA-256 verification
    if float(healer_layer0_load_s) > 0.0 and deep_model:
        healer_load_s = float(healer_layer0_load_s) * float(eff_layers) * (1.0 + 0.10 * float(eff_gpus - 1))
    elif deep_model and float(q_bytes_gib) >= 0.5:
        healer_load_s = (float(q_bytes_gib) / 0.50) * (1.0 + 0.10 * float(eff_gpus - 1))
    else:
        healer_load_s = 0.0
    patch_io_s = (float(predicted_disk_gb) / 0.80) if (deep_model and float(predicted_disk_gb) >= 0.5) else 0.0
    load_patch_est_s = healer_load_s + patch_io_s
    return {
        "estimated_s": max(0.01, teacher_est_s + train_est_s + val_est_s + load_patch_est_s),
        "teacher_s": teacher_est_s, "train_s": train_est_s, "val_s": val_est_s,
        "load_patch_s": load_patch_est_s, "train_step_est_s": train_step_est_s,
    }


def _model_max_pos(model_dir: Path) -> int | None:
    cfg_p = model_dir / "config.json"
    if not cfg_p.is_file():
        return None
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(cfg, dict):
        return None
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    for raw in (tc.get("max_position_embeddings"), cfg.get("max_position_embeddings")):
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return int(raw)
    return None


def _extract_advisories(text: str, *, stage_name: str) -> tuple[list[str], dict[str, Any]]:
    """Extract real warnings, Cholesky backend notes, offload notes, and peak memory hints from stage logs."""
    warnings_out: list[str] = []
    hints: dict[str, Any] = {}
    seen: set[str] = set()
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        low = ln.lower()
        if "warning:" in low or "[warning]" in low:
            msg = f"[{stage_name}] {ln}"
            if msg not in seen:
                seen.add(msg)
                warnings_out.append(msg)
        if "cpu" in low and "cholesky" in low:
            hints["cholesky_observed"] = "cpu-blas"
        elif "gpu" in low and "cholesky" in low and "cholesky_observed" not in hints:
            hints["cholesky_observed"] = "gpu"
        if "offload" in low and "expert" in low and ("enabl" in low or "active" in low or "chunk" in low):
            hints["expert_offload_observed"] = True
            msg = f"[{stage_name}] expert CPU offload active: {ln}"
            if msg not in seen:
                seen.add(msg)
                warnings_out.append(msg)
        if "triton" in low and ("not installed" in low or "missing" in low or "unavailable" in low or "fallback" in low):
            msg = f"[{stage_name}] {ln}"
            if msg not in seen:
                seen.add(msg)
                warnings_out.append(msg)
        if "flash-linear-attention" in low or "causal-conv1d" in low:
            msg = f"[{stage_name}] {ln}"
            if msg not in seen:
                seen.add(msg)
                warnings_out.append(msg)
    return warnings_out, hints


def _run_probe_subprocess(
    module: str,
    argv: list[str],
    *,
    stage_name: str,
    extra_env: dict[str, str] | None = None,
) -> tuple[float, str, str]:
    """Run one FITQ stage subprocess, measuring exact wall time and refusing loudly on non-zero exit."""
    cmd = [sys.executable, "-m", module, *argv]
    env = _subprocess_env(extra_env)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed_s = time.perf_counter() - t0
    if proc.returncode != 0:
        tail_err = "\n".join((proc.stderr or proc.stdout or "").splitlines()[-20:]).strip()
        raise TimeProbeError(
            f"time-probe stage {stage_name!r} ({module}) failed with exit code {proc.returncode}"
            + (f":\n{tail_err}" if tail_err else "")
        )
    return elapsed_s, proc.stdout or "", proc.stderr or ""


def _slice_prebuilt_calib(src_dir: Path, dst_dir: Path, *, max_rows: int) -> dict[str, Any]:
    """Create a validated ``<= max_rows`` prebuilt calibration slice inside ``dst_dir`` (no tokenizer needed)."""
    from fitq.convert.runtime.atomic import atomic_torch_save, atomic_write_json

    dst_dir.mkdir(parents=True, exist_ok=True)
    tok_p = src_dir / "tokens.pt"
    man_p = src_dir / "manifest.json"
    if not tok_p.is_file() or not man_p.is_file():
        raise TimeProbeError(f"prebuilt calibration directory {src_dir} missing tokens.pt or manifest.json")
    ids_full = torch.load(tok_p, map_location="cpu", weights_only=True)
    if ids_full.ndim != 2 or int(ids_full.shape[0]) < 1 or int(ids_full.shape[1]) < 2:
        raise TimeProbeError(f"{tok_p}: expected 2D int token tensor [rows, seq_len], got shape {tuple(ids_full.shape)}")
    n_take = min(int(max_rows), int(ids_full.shape[0]))
    ids_sub = ids_full[:n_take].contiguous().long()
    seq_len = int(ids_sub.shape[1])
    ids_sha = _sha256_tensor(ids_sub)
    atomic_torch_save(ids_sub, dst_dir / "tokens.pt")

    try:
        src_man = json.loads(man_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise TimeProbeError(f"cannot read {man_p}: {e}") from None
    if not isinstance(src_man, dict):
        src_man = {}

    files_meta: dict[str, Any] = {
        "tokens.pt": {"rows": n_take, "seq_len": seq_len, "ids_sha256": ids_sha},
    }
    for m_fname in ("kl_mask.pt", "valid_mask.pt"):
        mp = src_dir / m_fname
        if mp.is_file():
            m_full = torch.load(mp, map_location="cpu", weights_only=True)
            if m_full.ndim == 2 and int(m_full.shape[0]) >= n_take:
                m_sub = m_full[:n_take].contiguous().bool()
                atomic_torch_save(m_sub, dst_dir / m_fname)
                files_meta[m_fname] = {"rows": n_take, "seq_len": int(m_sub.shape[1]), "mask_sha256": _sha256_tensor(m_sub)}

    out_man: dict[str, Any] = {
        "format": "fitq-calib-ingest/1",
        "text_id": f"timeprobe_{ids_sha[:12]}",
        "rows": n_take,
        "base_rows": n_take,
        "seq_len": seq_len,
        "unbroken_rows": n_take,
        "stitched_rows": 0,
        "base_stitched_rows": 0,
        "files": files_meta,
    }
    for list_key in ("row_domains", "row_lengths", "row_session_ids", "domains"):
        val = src_man.get(list_key)
        if isinstance(val, list) and len(val) >= n_take:
            out_man[list_key] = val[:n_take]
    atomic_write_json(dst_dir / "manifest.json", out_man, indent=2, sort_keys=True, trailing_newline=True)
    return {"dir": str(dst_dir), "rows": n_take, "seq_len": seq_len, "source_rows": int(ids_full.shape[0]), "manifest": out_man}


def _prepare_probe_calib(
    *,
    model_dir: Path,
    q_plan: dict[str, Any],
    probe_calib_dir: Path,
    probe_rows: int,
    calib_specs: list[str] | None,
    trust_remote_code: bool,
) -> tuple[dict[str, Any], float, bool]:
    """Prepare tiny ``probe_rows``-row calibration dir in ``probe_calib_dir``; return ``(meta, elapsed_s, ingest_active)``."""
    from fitq.text import ingest as text_ingest

    ingest_stage = next((s for s in q_plan["stages"] if s["name"] == "ingest"), None)
    t0 = time.perf_counter()
    if ingest_stage is None:
        # Prebuilt calibration directory passed via --calib
        if not calib_specs:
            raise TimeProbeError("internal error: no ingest stage and no --calib source provided")
        parsed = text_ingest.parse_text_specs(calib_specs)
        src_dir = Path(parsed[0][1])
        meta = _slice_prebuilt_calib(src_dir, probe_calib_dir, max_rows=probe_rows)
        return meta, time.perf_counter() - t0, False

    cfg = dict(ingest_stage["config"])
    req_seq = int(cfg.get("seq_len") or 2048)
    m_pos = _model_max_pos(model_dir)
    eff_seq = min(req_seq, m_pos) if m_pos is not None else req_seq
    try:
        res = text_ingest.ingest_calibration_text(
            cfg["specs"],
            model_dir,
            probe_calib_dir,
            rows=int(probe_rows),
            extra_coverage_rows=0,
            seq_len=int(eff_seq),
            long_rows=0,
            domain_weights=cfg.get("domain_weights"),
            seed=int(cfg.get("seed", 0)),
            pack_mode=str(cfg.get("pack_mode", "single-doc")),
            no_stitch=bool(cfg.get("no_stitch", False)),
            pad_coverage_from_default=bool(cfg.get("pad_coverage_from_default", True)),
            trust_remote_code=bool(trust_remote_code),
        )
    except Exception as e:
        raise TimeProbeError(f"mini-calib ingest failed: {e}") from None
    man = res["manifest"]
    meta = {
        "dir": str(res["dir"]),
        "rows": int(man["rows"]),
        "seq_len": int(man["seq_len"]),
        "manifest": man,
    }
    return meta, time.perf_counter() - t0, True


def estimate_planned_heal_q_bytes(
    info: dict[str, Any],
    width_map: dict[str, Any] | None = None,
    *,
    uniform_bits: int | float | None = None,
) -> tuple[int, int, bool]:
    """Compute exact expected full-model GPU ``q_bytes`` for ``plan_vram_config`` (zero weight load).

    Strictly excludes host lookup tables (``table`` / ``table_const``), ``vision``, ``mtp``,
    ``embed_tokens``, and ``lm_head`` — matching ``fitq.heal.engine.estimate_checkpoint_q_bytes``.
    """
    groups = (width_map or {}).get("groups") if isinstance(width_map, dict) else {}
    if not isinstance(groups, dict):
        groups = {}
    q_bytes = 0
    for u in info.get("units") or ():
        role = str(getattr(u, "role", ""))
        if role in ("table", "table_const", "vision", "mtp", "embed", "lm_head"):
            continue
        numel = int(getattr(u, "numel", 0))
        if numel <= 0:
            continue
        keys = getattr(u, "keys", ()) or ()
        w = None
        for k in keys:
            if k in groups:
                w = str(groups[k]).strip().lower()
                break
        if w is None and uniform_bits is not None:
            w = "plain8" if float(uniform_bits) >= 8.0 else f"fq{uniform_bits:g}"
        is_exp = bool(getattr(u, "is_expert", False))
        if w == "exact":
            q_bytes += numel * 2
        elif w in ("plain8", "int8", "8"):
            q_bytes += numel * (1 if is_exp else 2)
        else:
            # Packed FITQ 2.0 weights unpack to uint8 (1 byte/element) in resident heal mode.
            q_bytes += numel

    # Include non-embedding exact decoder tensors (norms, routers, biases, conv1d) at layer >= 0.
    fixed_non_head = float(info.get("fixed_text_non_head_bytes") or 0.0)
    embed_int8 = float(info.get("embed_bytes_int8") or 0.0)
    non_embed_exact = max(0, int(round(fixed_non_head - embed_int8)))
    q_bytes += non_embed_exact

    n_layers = max(1, int(info.get("n_layers") or 1))
    is_moe = bool(info.get("is_moe", False))
    return int(q_bytes), n_layers, is_moe


def _sync_device(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _patch_layer0_for_heal_bench(
    arch: Any,
    layer: nn.Module,
    hx: Any,
    *,
    device: torch.device,
    offload_q: bool,
    stream_packed: bool,
    pin_offload_q: bool,
) -> tuple[list[nn.Parameter], list[Any]]:
    """Patch Layer 0's dense linears and routed experts identically to ``Fitq2SRowHealer``."""
    from fitq.convert.a8 import a8_block_size_for
    from fitq.eval_weights import _input_rht, _weight_in_rotated
    from fitq.heal.kernels import _Plain8MatmulSTEFn, quantize_activation_a8_ste
    from fitq.heal.modules import Fitq2PackedLinear, GroupedFitq2PackedExperts, _replace_submodule

    a8_block_size = a8_block_size_for(hx.meta.get("snapshot", "2.0"), hx.meta)
    lin_names = hx.linear_names()
    renames = (arch.st.arch.get("checkpoint_renames") or {}) if hasattr(arch, "st") else {}
    ckpt_local = (arch.st.arch.get("checkpoint_local") or {}) if hasattr(arch, "st") else {}
    ckpt_local_inv = {v: k for k, v in ckpt_local.items()}

    params = dict(layer.named_parameters())
    modules = dict(layer.named_modules())
    trainable_deltas: list[nn.Parameter] = []
    expert_mods: list[Any] = []

    for (li, short_name), tname in sorted(lin_names.items()):
        if li != 0:
            continue
        ent = hx.entry(tname)
        if str(ent.get("role", "")) == "table":
            continue
        candidates = [f"{short_name}.weight", short_name]
        if short_name in ckpt_local_inv:
            m_nm = ckpt_local_inv[short_name]
            candidates.extend([f"{m_nm}.weight", m_nm])
        for a_k, b_k in renames.items():
            if a_k in f"{short_name}.weight":
                rw = f"{short_name}.weight".replace(a_k, b_k)
                candidates.append(rw)
                if rw.endswith(".weight"):
                    candidates.append(rw[: -len(".weight")])
            if a_k in short_name:
                r = short_name.replace(a_k, b_k)
                candidates.extend([f"{r}.weight", r])
        target_key = next((c for c in candidates if c in params), None)
        if target_key is None:
            continue
        p = params[target_key]
        mod_path = target_key[: -len(".weight")] if target_key.endswith(".weight") else target_key
        mod = modules.get(mod_path)
        if ent["kind"] == "packed" and type(mod) is nn.Linear:
            rep = Fitq2PackedLinear(
                hx,
                tname,
                a8_block_size=a8_block_size,
                bias=mod.bias,
                device=device,
                offload_q=offload_q,
                stream_packed=stream_packed,
                pin_offload_q=pin_offload_q,
            )
            _replace_submodule(layer, mod_path, rep)
            trainable_deltas.append(rep.delta)
        else:
            u_in = _input_rht(hx, tname, device)
            if u_in is not None and type(mod) is nn.Linear:
                w_hi = _weight_in_rotated(hx, tname).to(device=device, dtype=p.dtype)
                p.data.copy_(w_hi)

                def _make_p8_fwd(u_obj, bsz: int | None):
                    def _fwd(self_m, x_in: torch.Tensor) -> torch.Tensor:
                        a_sc = quantize_activation_a8_ste(x_in, u_obj, bsz, out_dtype=torch.bfloat16)
                        y = _Plain8MatmulSTEFn.apply(a_sc, self_m.weight)
                        if self_m.bias is not None:
                            y = y + self_m.bias.float()
                        return y.to(x_in.dtype)

                    return _fwd

                mod.forward = types.MethodType(_make_p8_fwd(u_in, a8_block_size), mod)
            else:
                p.data.copy_(hx.weight(tname).to(device=device, dtype=p.dtype))

    if 0 in hx._experts:
        ex_mod = arch.experts(layer)
        if ex_mod is not None:
            ex_path = getattr(arch.st, "experts_module", "mlp.experts")
            rep_ex = GroupedFitq2PackedExperts(
                hx,
                0,
                ex_mod,
                a8_block_size=a8_block_size,
                device=device,
                offload_q=offload_q,
                stream_packed=stream_packed,
                pin_offload_q=pin_offload_q,
            )
            _replace_submodule(layer, ex_path, rep_ex)
            expert_mods.append(rep_ex)
            trainable_deltas.extend([rep_ex.delta_gu, rep_ex.delta_dn])
            ex_mod.__dict__.pop("forward", None)

    l_src = getattr(arch, "layer_src", {}).get(0, {})
    for local_name, p in layer.named_parameters():
        src_list = l_src.get(local_name)
        tn = src_list[0] if (src_list and len(src_list) == 1) else f"{arch.layer_prefix(0)}{local_name}"
        if tn in hx.tensors and hx.tensors[tn].get("kind") == "exact":
            p.data.copy_(hx.weight(tn).to(device=device, dtype=p.dtype))
        p.requires_grad_(False)
    for d_p in trainable_deltas:
        d_p.requires_grad_(True)
    layer.eval()
    return trainable_deltas, expert_mods


def _benchmark_heal_stage(
    *, model_dir: Path, layer0_out_dir: Path, probe_calib_dir: Path, info: dict[str, Any],
    width_map: dict[str, Any] | None, uniform_bits: int | float | None, probe_device: str,
    n_gpus: int, n_layers: int, n_apps: int, seq_len: int, has_personal: bool,
    trust_remote_code: bool, predicted_disk_gb: float = 0.0, model_weight_gb: float = 0.0,
    host_table_gb: float = 0.0, hout_fwd_row_s: float | None = None,
    hout_fwd_layer_read_s: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Run real Layer-0 heal teacher + 2-step fwd/bwd micro-benchmark in exact ``plan_vram_config`` mode."""
    from fitq.convert.families import load_arch
    from fitq.convert.runner import arch_schedule_info
    from fitq.eval_weights import HxTableRowCache, _hx_host_tables_ctx, _layer_quant_table_names
    from fitq.format.container import HxFile
    from fitq.heal.engine import HealConfig, plan_vram_config
    from fitq.heal.kernels import clear_a8_ste_memo

    dev = torch.device(probe_device)
    heal_cfg = HealConfig(seq_len=int(seq_len), trust_remote_code=bool(trust_remote_code))
    local_batch_rows = max(1, int(math.ceil(float(heal_cfg.batch_rows) / float(max(1, n_gpus)))))
    q_bytes, q_n_layers, q_is_moe = estimate_planned_heal_q_bytes(
        info, width_map, uniform_bits=uniform_bits,
    )
    vplan = plan_vram_config(
        model_dir,
        layer0_out_dir,
        device=dev,
        local_batch_rows=local_batch_rows,
        seq_len=int(seq_len),
        cfg=heal_cfg,
        world_size=max(1, n_gpus),
        q_bytes_override=(q_bytes, q_n_layers, q_is_moe),
    )
    weight_mode = str(vplan["weight_mode"])
    offload_q = bool(vplan["offload_q"])
    stream_packed = bool(vplan["stream_packed"])
    pin_offload_q = bool(vplan["pin_offload_q"])
    ckpt_mask = list(vplan.get("ckpt_mask") or [True] * max(1, n_layers))
    ckpt_l0 = bool(ckpt_mask[0]) if ckpt_mask else True

    warnings_out: list[str] = []
    if weight_mode == "offload":
        warnings_out.append(
            f"[heal] GPU VRAM ({vplan['free_vram_gib']:.1f} GiB free) < resident heal need "
            f"(q={vplan['q_bytes_gib']:.1f} GiB); auto-selecting CPU offload mode (~6-8x slower than resident)"
        )
    elif weight_mode == "stream":
        warnings_out.append(
            f"[heal] VRAM/RAM tight (free_vram={vplan['free_vram_gib']:.1f} GiB, "
            f"avail_ram={vplan['host_ram_avail_gib']:.1f} GiB, q={vplan['q_bytes_gib']:.1f} GiB); "
            "auto-selecting on-the-fly mmap stream mode (slowest heal mode)"
        )

    ids_all = torch.load(probe_calib_dir / "tokens.pt", map_location="cpu", weights_only=True).long()
    n_avail = int(ids_all.shape[0])
    micro_bs_probe = max(1, min(int(vplan["micro_bs"]), n_avail, 2))
    teacher_bs_probe = max(1, min(int(vplan["eval_bs"]), n_avail, 2))
    ids_step = ids_all[:micro_bs_probe].contiguous()
    ids_teach = ids_all[:teacher_bs_probe].contiguous()

    t_probe0 = time.perf_counter()
    arch = None
    hx_obj = None
    read_pool: ThreadPoolExecutor | None = None
    with contextlib.redirect_stdout(sys.stderr):
        try:
            arch = load_arch(model_dir, device=dev, dtype=torch.bfloat16)
            sched_info = arch_schedule_info(arch)
            arch.embed_w = arch.embed_w.cpu()
            read_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="f2tp-heal")
            arch.read_pool = read_pool

            def _embed_subset(ids_c: torch.Tensor) -> torch.Tensor:
                uniq, inv = torch.unique(ids_c.reshape(-1), return_inverse=True)
                sub_w = arch.embed_w.index_select(0, uniq).to(device=dev, dtype=torch.bfloat16)
                sub_ids = inv.reshape_as(ids_c)
                prev_w = arch.embed_w
                arch.embed_w = sub_w
                try:
                    return arch.embed(sub_ids).to(device=dev, dtype=torch.bfloat16)
                finally:
                    arch.embed_w = prev_w

            def _run_l0(layer_m: nn.Module, x_in: torch.Tensor, ids_b: torch.Tensor) -> torch.Tensor:
                if sched_info.is_looped:
                    return arch.run_layer(layer_m, 0, x_in, ids=ids_b, app=0)
                return arch.run_layer(layer_m, 0, x_in, ids=ids_b)

            # 1) Teacher-pass layer load + host-table lookup + forward throughput on unquantized Layer 0
            t_ld0 = time.perf_counter()
            raw0 = arch.read_layer(0, read_pool)
            layer0_orig = arch.build_layer(0, raw=raw0)
            del raw0
            teacher_layer0_load_s = max(0.0, time.perf_counter() - t_ld0)
            layer0_orig.eval()
            ple_layers_attr = list(getattr(arch, "ple_layers", ()) or ())
            n_ple_layers = len(ple_layers_attr)
            ple_probe_row_s = 0.0
            if n_ple_layers > 0 and hasattr(arch, "ple_cache"):
                try:
                    t_ple0 = time.perf_counter()
                    with arch.ple_cache([ple_layers_attr[0]], ids_teach, max_bytes=256 << 20):
                        pass
                    ple_probe_row_s = max(0.0, time.perf_counter() - t_ple0) / float(max(1, teacher_bs_probe))
                except Exception:
                    ple_probe_row_s = 0.0
            with torch.no_grad():
                x_t = _embed_subset(ids_teach)
                _ = _run_l0(layer0_orig, x_t, ids_teach)
                _sync_device(dev)
                t_t0 = time.perf_counter()
                _ = _run_l0(layer0_orig, x_t, ids_teach)
                _sync_device(dev)
                teacher_layer0_s = max(1e-5, time.perf_counter() - t_t0)
                teacher_s_per_row_layer = teacher_layer0_s / float(teacher_bs_probe)
            del layer0_orig, x_t

            # 2) Quantized Layer-0 load/patch + forward+backward (2 steps) + val forward in exact weight_mode
            t_hl0 = time.perf_counter()
            hx_obj = HxFile(layer0_out_dir, device=dev, need={0})
            supports_skip_exp = "skip_routed_experts" in inspect.signature(arch.build_layer).parameters
            if (0 in hx_obj._experts) and supports_skip_exp:
                layer0_q = arch.build_layer(0, skip_routed_experts=True)
            else:
                raw_q = arch.read_layer(0, read_pool)
                layer0_q = arch.build_layer(0, raw=raw_q)
                del raw_q
            trainable_deltas, _exp_mods = _patch_layer0_for_heal_bench(
                arch,
                layer0_q,
                hx_obj,
                device=dev,
                offload_q=offload_q,
                stream_packed=stream_packed,
                pin_offload_q=pin_offload_q,
            )
            healer_layer0_load_s = max(0.0, time.perf_counter() - t_hl0)
            has_l0_tables = bool(_layer_quant_table_names(arch, hx_obj, 0))
            tbl_cache = HxTableRowCache(hx_obj, dtype=torch.bfloat16, max_bytes=64 << 20) if has_l0_tables else None

            def _run_l0_q(x_in: torch.Tensor) -> torch.Tensor:
                if has_l0_tables:
                    with _hx_host_tables_ctx(arch, hx_obj, 0, (), dtype=torch.bfloat16, row_cache=tbl_cache):
                        return _run_l0(layer0_q, x_in, ids_step)
                return _run_l0(layer0_q, x_in, ids_step)

            with torch.no_grad():
                x_base = _embed_subset(ids_step)

            def _one_fb_step() -> float:
                clear_a8_ste_memo()
                for p_d in trainable_deltas:
                    p_d.grad = None
                x_in = x_base.detach().clone().requires_grad_(True)
                _sync_device(dev)
                ts = time.perf_counter()
                if ckpt_l0:
                    y = ckpt_utils.checkpoint(_run_l0_q, x_in, use_reentrant=False)
                else:
                    y = _run_l0_q(x_in)
                grad_out = torch.ones_like(y) * (1.0 / max(1.0, float(y.numel())))
                y.backward(grad_out)
                _sync_device(dev)
                dt = max(1e-5, time.perf_counter() - ts)
                del x_in, y, grad_out
                return dt

            # 1 warmup + 2 timed forward+backward steps
            _ = _one_fb_step()
            step_times = [_one_fb_step(), _one_fb_step()]
            step_layer0_s = sum(step_times) / float(len(step_times))

            with torch.no_grad():
                clear_a8_ste_memo()
                _sync_device(dev)
                tv0 = time.perf_counter()
                _ = _run_l0_q(x_base)
                _sync_device(dev)
                val_fwd_layer0_s = max(1e-5, time.perf_counter() - tv0)

            del layer0_q, x_base, trainable_deltas
        finally:
            if hx_obj is not None:
                hx_obj.close()
            if read_pool is not None:
                read_pool.shutdown(wait=True)
            if arch is not None:
                del arch
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    measured_probe_s = time.perf_counter() - t_probe0
    teacher_rows = heal_cfg.train_rows + heal_cfg.val_rows + (heal_cfg.guard_rows if has_personal else 0)
    h_proj = project_heal_eta(
        teacher_s_per_row_layer=teacher_s_per_row_layer, step_layer0_s=step_layer0_s,
        val_fwd_layer0_s=val_fwd_layer0_s, micro_bs_probe=micro_bs_probe,
        local_batch_rows=local_batch_rows, n_gpus=n_gpus, n_layers=n_layers, n_apps=n_apps,
        n_checkpointed_layers=int(vplan["n_checkpointed_layers"]), ckpt_l0=ckpt_l0,
        train_rows=heal_cfg.train_rows, val_rows=heal_cfg.val_rows, guard_rows=heal_cfg.guard_rows,
        has_personal=has_personal, steps=heal_cfg.steps, eval_every=heal_cfg.eval_every,
        alpha_candidates=tuple(heal_cfg.alpha_candidates), has_table=bool(info.get("has_table", False)),
        q_bytes_gib=float(vplan["q_bytes_gib"]), predicted_disk_gb=predicted_disk_gb,
        model_weight_gb=model_weight_gb, host_table_gb=host_table_gb,
        teacher_layer0_load_s=teacher_layer0_load_s, healer_layer0_load_s=healer_layer0_load_s,
        ple_probe_row_s=ple_probe_row_s, n_ple_layers=n_ple_layers,
        hout_fwd_row_s=hout_fwd_row_s, hout_fwd_layer_read_s=hout_fwd_layer_read_s,
    )
    teacher_est_s, train_est_s, val_est_s = h_proj["teacher_s"], h_proj["train_s"], h_proj["val_s"]
    load_patch_est_s, estimated_s = h_proj["load_patch_s"], h_proj["estimated_s"]
    scale_factor = estimated_s / max(1e-6, measured_probe_s)
    vplan_clean = {k: v for k, v in vplan.items() if k != "ckpt_mask"}
    stage_rec = {
        "name": "heal", "active": True,
        "measured_probe_s": round(measured_probe_s, 3), "scale_factor": round(scale_factor, 3),
        "estimated_s": round(estimated_s, 2), "low_s": round(estimated_s * 0.80, 2), "high_s": round(estimated_s * 1.25, 2),
        "mode": weight_mode,
        "notes": (
            f"mode={weight_mode}, q={vplan['q_bytes_gib']:.2f} GiB, est_vram={vplan['est_vram_gib']:.1f} GiB, "
            f"micro_bs={vplan['micro_bs']}, ckpt={vplan['n_checkpointed_layers']}/{vplan['n_layers']}L; "
            f"L0 step={step_layer0_s:.3f}s -> {heal_cfg.steps} steps (~{format_duration(train_est_s)}) + "
            f"teacher {teacher_rows}r (~{format_duration(teacher_est_s)}) + val (~{format_duration(val_est_s)})"
            + (f" + load/patch (~{format_duration(load_patch_est_s)})" if load_patch_est_s > 1.0 else "")
        ),
        "breakdown_s": {
            "teacher_s": round(teacher_est_s, 2), "train_s": round(train_est_s, 2),
            "val_s": round(val_est_s, 2), "load_patch_s": round(load_patch_est_s, 2),
            "train_step_est_s": round(h_proj["train_step_est_s"], 3),
            "layer0_step_s": round(step_layer0_s, 4), "layer0_teacher_row_s": round(teacher_s_per_row_layer, 4),
        },
    }
    return stage_rec, vplan_clean, warnings_out


def _build_canonical_quantize_ns(
    *,
    model_dir: Path,
    opts: dict[str, Any],
    plan_summary: dict[str, Any],
    scratch_dir: Path,
    gpus_spec: str | None,
    device: str,
    calib_specs: list[str] | None,
    starts: int | None,
    heal: bool,
    seq_len: str | int,
    calib_rows: int | None,
    trust_remote_code: bool,
    threads: int,
) -> tuple[argparse.Namespace, list[str]]:
    """Construct an exact ``fitq.quantize`` Namespace so stage resolution has zero drift vs ``fitq convert``."""
    from fitq import quantize as fq_quantize

    warnings_out: list[str] = []
    out_dummy = scratch_dir / "plan_out"
    work_dummy = scratch_dir / "plan_work"
    argv: list[str] = [str(model_dir), str(out_dummy), "--work", str(work_dummy), "--threads", str(int(threads))]

    has_target = any(opts.get(k) is not None for k in ("target_gb", "bpw", "bits"))
    if opts.get("target_gb") is not None:
        argv += ["--size", f"{float(opts['target_gb']):g}G"]
    elif opts.get("bpw") is not None:
        argv += ["--bpw", f"{float(opts['bpw']):g}"]
    elif opts.get("bits") is not None:
        argv += ["--bits", f"{opts['bits']:g}"]
    else:
        from fitq.budget.preset_helpers import is_all_model_roles_pinned

        info_p = automap.inspect_model(model_dir, model_settings=opts.get("model_settings"), fmt=DEFAULT_FORMAT)
        if not is_all_model_roles_pinned(info_p, opts.get("role_widths")):
            argv += ["--bpw", "4.0"]

    if opts.get("personalize"):
        argv += ["--personalize", str(opts["personalize"])]
    if opts.get("fast_conversion"):
        argv.append("--fast-conversion")
    eff_table = opts.get("table")
    if plan_summary.get("has_table") and eff_table is None:
        raw_tm = str(plan_summary.get("table_mode") or "exact").strip().lower()
        eff_table = "int8" if raw_tm == "int8row" else raw_tm
        warnings_out.append(
            f"[plan] model has host lookup tables; probed with --table {eff_table} "
            "(pass --table explicitly when running fitq convert)"
        )
    if eff_table is not None:
        argv += ["--table", "int8" if eff_table == "int8row" else str(eff_table)]
    if opts.get("drafter"):
        argv += ["--drafter", str(opts["drafter"])]
    if opts.get("drafter_experts"):
        argv += ["--drafter-experts", str(opts["drafter_experts"])]
    if opts.get("vision"):
        argv += ["--vision", str(opts["vision"])]
    if opts.get("embedding"):
        argv += ["--embedding", "int8" if opts["embedding"] == "int8row" else str(opts["embedding"])]
    if opts.get("max_expert_codes_per_layer") is not None:
        argv += ["--max-expert-codes", str(int(opts["max_expert_codes_per_layer"]))]
    if opts.get("single_node"):
        argv.append("--single-node")
    if opts.get("sensitivity"):
        argv += ["--sensitivity", str(opts["sensitivity"])]
    if opts.get("sensitivity_method"):
        argv += ["--sensitivity-method", str(opts["sensitivity_method"])]
    if opts.get("model_settings"):
        argv += ["--model-settings", str(opts["model_settings"])]
    if opts.get("role_widths"):
        rw_parts = [f"{r}={','.join(ws)}" for r, ws in sorted(opts["role_widths"].items())]
        if rw_parts:
            argv += ["--role-widths", ",".join(rw_parts)]
    if calib_specs:
        for c in calib_specs:
            argv += ["--calib", str(c)]
    if starts is not None:
        argv += ["--starts", str(int(starts))]
    if heal:
        argv.append("--heal")
    if calib_rows is not None:
        argv += ["--calib-rows", str(int(calib_rows))]
    if seq_len is not None:
        argv += ["--seq-len", str(seq_len)]
    if trust_remote_code:
        argv.append("--trust-remote-code")

    dev_s = str(device or "auto").strip().lower()
    g_s = "auto" if gpus_spec is None else str(gpus_spec).strip()
    if dev_s != "auto":
        argv += ["--device", dev_s]
    if g_s != "auto":
        argv += ["--gpus", g_s]

    q_ns = fq_quantize.parser().parse_args(argv)
    if not has_target and opts.get("role_widths") and getattr(q_ns, "bpw", None) is None:
        # Let _build_plan_with_automap handle all-pinned roles; if not all pinned, fallback to 4.0.
        pass
    return q_ns, warnings_out


def _resolve_cholesky_label(probe_info: dict[str, Any], probe_device: str, hints: dict[str, Any]) -> str:
    if hints.get("cholesky_observed"):
        return str(hints["cholesky_observed"])
    if probe_device == "cpu" or probe_info.get("backend") == "cpu":
        return "cpu-blas"
    if probe_device.startswith("mps") or probe_info.get("backend") == "mps":
        return "cpu-blas (mps)"
    fp64 = str(probe_info.get("fp64_tier") or "unknown")
    if fp64 == "1/64":
        return "cpu-blas (auto for 1/64 FP64 GPU)"
    if fp64 == "1/2":
        return "gpu-fp64 (1/2 FP64 datacenter GPU)"
    return "auto"


def run_time_probe(
    model_dir: Path | str,
    opts: dict[str, Any],
    *,
    plan: dict[str, Any] | None = None,
    probe_rows: int = 4,
    gpus_spec: str | None = "auto",
    device: str = "auto",
    calib_specs: list[str] | None = None,
    starts: int | None = None,
    heal: bool = False,
    seq_len: str | int = "2048",
    calib_rows: int | None = None,
    trust_remote_code: bool = False,
    threads: int = 6,
    scratch_parent: Path | str | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run real-hardware stage-by-stage timing probe in a temporary scratch dir (always cleaned up)."""
    from fitq import quantize as fq_quantize
    from fitq.plan import compute_plan

    if isinstance(probe_rows, bool) or not isinstance(probe_rows, int) or probe_rows < 1:
        raise TimeProbeError(f"--time-probe-rows must be an integer >= 1, got {probe_rows!r}")
    if starts is not None and (isinstance(starts, bool) or int(starts) not in (1, 2, 4)):
        raise TimeProbeError(f"--starts must be 1, 2, or 4, got {starts!r}")

    model_path = Path(model_dir)
    if not model_path.is_dir() or not (model_path / "config.json").is_file():
        raise TimeProbeError(f"MODEL {model_path}: directory with config.json not found")

    if trust_remote_code:
        os.environ["FITQ_TRUST_REMOTE_CODE"] = "1"

    log = log_fn or (lambda msg: print(f"[fitq time-probe] {msg}", file=sys.stderr, flush=True))
    t_total0 = time.perf_counter()

    base_plan = plan if plan is not None else compute_plan(model_path, opts)
    plan_summary = base_plan["summary"]
    info = automap.inspect_model(model_path, model_settings=opts.get("model_settings"), fmt=DEFAULT_FORMAT)

    scratch_dir = Path(
        tempfile.mkdtemp(
            prefix="fitq-time-probe-",
            dir=(str(scratch_parent) if scratch_parent is not None else None),
        )
    )
    warnings_all: list[str] = []
    obs_hints: dict[str, Any] = {}
    heal_vram_plan: dict[str, Any] | None = None

    try:
        q_ns, ns_warns = _build_canonical_quantize_ns(
            model_dir=model_path,
            opts=opts,
            plan_summary=plan_summary,
            scratch_dir=scratch_dir,
            gpus_spec=gpus_spec,
            device=device,
            calib_specs=calib_specs,
            starts=starts,
            heal=heal,
            seq_len=seq_len,
            calib_rows=calib_rows,
            trust_remote_code=trust_remote_code,
            threads=threads,
        )
        warnings_all.extend(ns_warns)
        try:
            q_plan, auto_map_doc = fq_quantize._build_plan_with_automap(q_ns)
        except fq_quantize.QuantizeError as e:
            raise TimeProbeError(str(e)) from None

        if auto_map_doc is not None and "auto_width_map" in q_plan:
            wm_path = Path(q_plan["auto_width_map"]["path"])
            wm_path.parent.mkdir(parents=True, exist_ok=True)
            automap.write_width_map(auto_map_doc, wm_path)

        probe_info = probe_hardware(target_path=scratch_dir)
        gpus = list(q_plan.get("gpus") or [])
        n_gpus = max(1, len(gpus))
        probe_gpu = gpus[0] if gpus else None
        probe_device = "cuda:0" if probe_gpu is not None else str(q_plan.get("device") or "cpu")
        base_sub_env: dict[str, str] = {}
        if probe_gpu is not None:
            base_sub_env.update(_gpu_env(probe_gpu))
        if trust_remote_code:
            base_sub_env["FITQ_TRUST_REMOTE_CODE"] = "1"

        n_layers = max(1, int(info.get("n_layers") or plan_summary.get("n_layers") or 1))
        lp_info = info.get("loop_passes")
        lp_dict = lp_info if isinstance(lp_info, dict) else {}
        n_apps = max(n_layers, int(info.get("n_apps") or sum(int(lp_dict.get(l, 1)) for l in range(n_layers))))
        is_moe = bool(q_plan.get("moe", False))
        is_looped = bool(q_plan.get("looped", False))
        fast_conv = bool(q_plan.get("fast_conversion", False))
        predicted_disk_gb = float(plan_summary.get("disk_gb") or q_plan["sizing"].get("disk_gb") or 0.0)

        stage_map = {s["name"]: s for s in q_plan["stages"]}
        stages_out: list[dict[str, Any]] = []

        # ------------------------------------------------------------------
        # Stage 1: Mini-calib ingest
        # ------------------------------------------------------------------
        probe_calib_dir = scratch_dir / "probe_calib"
        log(f"1/5 preparing {probe_rows}-row mini calibration cache...")
        with contextlib.redirect_stdout(sys.stderr):
            calib_meta, t_ingest_probe, ingest_active = _prepare_probe_calib(
                model_dir=model_path,
                q_plan=q_plan,
                probe_calib_dir=probe_calib_dir,
                probe_rows=int(probe_rows),
                calib_specs=calib_specs,
                trust_remote_code=trust_remote_code,
            )
        actual_probe_rows = int(calib_meta["rows"])
        eff_seq_len = int(calib_meta["seq_len"])
        if ingest_active:
            ing_cfg = stage_map["ingest"]["config"]
            target_ing_rows = (
                int(ing_cfg.get("rows") or actual_probe_rows)
                + int(ing_cfg.get("extra_coverage_rows") or 0)
                + int(ing_cfg.get("long_rows") or 0)
            )
            if "ingest_personal" in stage_map:
                target_ing_rows += int(stage_map["ingest_personal"]["config"].get("rows") or 0)
            ing_scale = max(1.0, math.sqrt(float(target_ing_rows) / float(max(1, actual_probe_rows))))
            ing_est = max(0.5, t_ingest_probe * ing_scale)
            stages_out.append({
                "name": "ingest",
                "active": True,
                "measured_probe_s": round(t_ingest_probe, 3),
                "scale_factor": round(ing_scale, 3),
                "estimated_s": round(ing_est, 2),
                "low_s": round(ing_est * 0.75, 2),
                "high_s": round(ing_est * 1.35, 2),
                "mode": "cpu-tokenize",
                "notes": f"probed {actual_probe_rows}x{eff_seq_len} -> target {target_ing_rows} total rows",
            })
        else:
            stages_out.append({
                "name": "ingest",
                "active": False,
                "measured_probe_s": round(t_ingest_probe, 3),
                "scale_factor": 0.0,
                "estimated_s": 0.0,
                "low_s": 0.0,
                "high_s": 0.0,
                "mode": "prebuilt",
                "notes": f"prebuilt --calib dir ({calib_meta.get('source_rows', actual_probe_rows)}x{eff_seq_len}); skipped in convert",
            })

        # ------------------------------------------------------------------
        # Stage 2: Sensitivity (only if active in canonical plan)
        # ------------------------------------------------------------------
        model_weight_gb = _model_safetensors_gb(model_path)
        hidden_size = int(info.get("hidden_size") or 4096)
        host_ram_avail_gib = probe_info.get("host_ram_avail_gib")
        is_cuda_probe = probe_device.startswith("cuda")
        host_table_gb = float(plan_summary.get("host_table_gb") or q_plan["sizing"].get("host_table_gb") or 0.0)
        n_experts_info = int(info.get("n_experts") or 0)
        top_k_info = int(info.get("top_k") or 1)

        gen_sens = stage_map.get("sensitivity")
        pers_sens = stage_map.get("sensitivity_personal")
        sens_active = (gen_sens is not None) or (pers_sens is not None)
        probe_hout_dir = scratch_dir / "probe_hout"
        ref_sens_stage = gen_sens if gen_sens is not None else pers_sens
        fused_hout_active = bool(
            sens_active and (stage_map.get("hout") is None)
            and ref_sens_stage is not None and ("--emit-hout" in (ref_sens_stage.get("argv") or ()))
        )
        sens_probe_ctx: dict[str, Any] | None = None
        sens_stage_idx = len(stages_out)
        if sens_active:
            ref_stage = ref_sens_stage
            assert ref_stage is not None
            target_sens_rows = _parse_int_flag(ref_stage["argv"], "--max-rows", 256) or 256
            target_sens_probes = _parse_int_flag(ref_stage["argv"], "--probes", 4) or 4
            n_sens_passes = (1 if gen_sens is not None else 0) + (1 if pers_sens is not None else 0)
            probe_sens_dir = scratch_dir / "probe_sens"
            probe_sens_probes = 2
            sens_argv = [
                "--model", str(model_path), "--text", str(probe_calib_dir), "--out", str(probe_sens_dir),
                "--device", probe_device, "--format", DEFAULT_FORMAT, "--max-rows", str(actual_probe_rows),
                "--max-tokens", str(eff_seq_len), "--probes", str(probe_sens_probes),
            ]
            if fused_hout_active:
                sens_argv += ["--emit-hout", str(probe_hout_dir), "--hout-sums", "split"]
            if opts.get("single_node"):
                sens_argv.append("--single-node")
            if opts.get("model_settings"):
                sens_argv += ["--model-settings", str(opts["model_settings"])]
            log(f"2/5 timing sensitivity ({actual_probe_rows} rows x {probe_sens_probes} probes on {probe_device})...")
            t_sens_s, out_s, err_s = _run_probe_subprocess(
                "fitq.budget.fisher_sens", sens_argv, stage_name="sensitivity",
                extra_env={**base_sub_env, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
            )
            sens_log_txt = out_s + "\n" + err_s
            w_s, h_s = _extract_advisories(sens_log_txt, stage_name="sensitivity")
            warnings_all.extend(w_s)
            obs_hints.update(h_s)
            sens_parsed = parse_sensitivity_log(sens_log_txt)
            sens_probe_ctx = {
                "t_sens_s": t_sens_s, "probe_rows": actual_probe_rows, "probe_probes": probe_sens_probes,
                "target_rows": target_sens_rows, "target_probes": target_sens_probes,
                "n_sens_passes": n_sens_passes, "parsed_log": sens_parsed,
            }
            s_proj = project_sensitivity_eta(
                t_sens_s=t_sens_s, probe_rows=actual_probe_rows, probe_probes=probe_sens_probes,
                target_rows=target_sens_rows, target_probes=target_sens_probes, n_gpus=n_gpus,
                n_sens_passes=n_sens_passes, is_moe=is_moe, is_cuda=is_cuda_probe, seq_len=eff_seq_len,
                n_apps=n_apps, hidden_size=hidden_size, model_weight_gb=model_weight_gb,
                host_ram_avail_gib=host_ram_avail_gib,
                sensitivity_method=str(q_plan.get("sensitivity_method", "fisher")),
                parsed_log=sens_parsed,
            )
            sens_est, sens_scale = s_proj["estimated_s"], s_proj["scale_factor"]
            sens_mode = (
                f"{q_plan.get('sensitivity_method', 'fisher')} ({target_sens_rows}x{target_sens_probes}"
                + ("+fused H_out" if fused_hout_active else "")
                + (f" x{n_sens_passes} gen+pers" if n_sens_passes > 1 else "")
                + (f", {n_gpus} GPUs" if n_gpus > 1 else "") + ")"
            )
            stages_out.append({
                "name": "sensitivity", "active": True,
                "measured_probe_s": round(t_sens_s, 3), "scale_factor": round(sens_scale, 3),
                "estimated_s": round(sens_est, 2), "low_s": round(sens_est * 0.80, 2), "high_s": round(sens_est * 1.25, 2),
                "mode": sens_mode,
                "notes": (
                    f"probed {actual_probe_rows}r x P={probe_sens_probes} -> {target_sens_rows}r x P={target_sens_probes}"
                    + (" (+ personal pass)" if n_sens_passes > 1 else "")
                    + (f" sharded/{n_gpus} GPUs ({s_proj['n_chunks_target']} chunks/shard)" if n_gpus > 1 else "")
                ),
                "breakdown_s": {"fixed_io_s": round(s_proj["fixed_proj_s"], 2), "compute_s": round(s_proj["compute_proj_s"], 2)},
            })
        else:
            stages_out.append({
                "name": "sensitivity", "active": False, "measured_probe_s": 0.0, "scale_factor": 0.0,
                "estimated_s": 0.0, "low_s": 0.0, "high_s": 0.0, "mode": "skipped",
                "notes": "skipped (structural/direct allocation, pinned roles, or precomputed --sensitivity)",
            })

        # ------------------------------------------------------------------
        # Stage 3: Two-sided H_out (only if active; skipped on MoE --fast-conversion)
        # ------------------------------------------------------------------
        hout_stage = stage_map.get("hout")
        hout_active = hout_stage is not None
        probe_hout_rows = actual_probe_rows
        hout_parsed: dict[str, Any] | None = None
        hout_fwd_layer_read_s: float | None = None
        hout_fwd_row_s: float | None = None
        if hout_active:
            assert hout_stage is not None
            target_hout_rows = _parse_int_flag(hout_stage["argv"], "--rows")
            if target_hout_rows is None:
                target_hout_rows = int(stage_map["ingest"]["config"].get("rows") or actual_probe_rows) if "ingest" in stage_map else int(calib_meta.get("source_rows") or actual_probe_rows)
            probe_hout_rows = min(actual_probe_rows, 2 if n_layers > 16 else actual_probe_rows)
            hout_argv = [
                "--model", str(model_path), "--text", str(probe_calib_dir), "--out", str(probe_hout_dir),
                "--device", probe_device, "--threads", str(int(threads)), "--experts", "off",
                "--sums", "split", "--row-chunk", "auto", "--segment", "1", "--max-minutes", "0",
                "--rows", str(probe_hout_rows),
            ]
            if "--no-mtp" in hout_stage["argv"]:
                hout_argv.append("--no-mtp")
            if opts.get("model_settings"):
                hout_argv += ["--model-settings", str(opts["model_settings"])]
            wm_in_hout = _parse_str_flag(hout_stage["argv"], "--width-map")
            if wm_in_hout and Path(wm_in_hout).is_file():
                hout_argv += ["--width-map", wm_in_hout]
            log(f"3/5 timing two-sided H_out ({probe_hout_rows} rows across {n_layers}L on {probe_device})...")
            t_hout_s, out_h, err_h = _run_probe_subprocess(
                "fitq.convert.hout", hout_argv, stage_name="hout",
                extra_env={**base_sub_env, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
            )
            hout_log_txt = out_h + "\n" + err_h
            w_h, h_h = _extract_advisories(hout_log_txt, stage_name="hout")
            warnings_all.extend(w_h)
            obs_hints.update(h_h)
            hout_parsed = parse_hout_log(hout_log_txt)
            if hout_parsed.get("parsed"):
                if hout_parsed["fwd_layer_read_s"] > 0.0:
                    hout_fwd_layer_read_s = float(hout_parsed["fwd_layer_read_s"])
                if hout_parsed["fwd_rows_warm_s"] > 0.0:
                    hout_fwd_row_s = float(hout_parsed["fwd_rows_warm_s"]) / float(max(1, probe_hout_rows))

            rc_flag = _parse_str_flag(hout_stage["argv"], "--row-chunk", "auto") or "auto"
            hout_n_waves = int((hout_stage.get("multi_gpu") or {}).get("n_waves") or 1)
            h_proj = project_hout_eta(
                t_hout_s=t_hout_s, probe_hout_rows=probe_hout_rows, target_hout_rows=target_hout_rows,
                n_gpus=n_gpus, n_layers=n_layers, seq_len=eff_seq_len, hidden_size=hidden_size,
                model_weight_gb=model_weight_gb, row_chunk_flag=rc_flag, n_waves=hout_n_waves,
                host_ram_avail_gib=host_ram_avail_gib, parsed_log=hout_parsed,
            )
            hout_est, hout_scale = h_proj["estimated_s"], h_proj["scale_factor"]
            stages_out.append({
                "name": "hout", "active": True,
                "measured_probe_s": round(t_hout_s, 3), "scale_factor": round(hout_scale, 3),
                "estimated_s": round(hout_est, 2), "low_s": round(hout_est * 0.80, 2), "high_s": round(hout_est * 1.25, 2),
                "mode": f"twosided split ({target_hout_rows} rows" + (f", {n_gpus} GPUs" if n_gpus > 1 else "") + ")",
                "notes": (
                    f"probed {probe_hout_rows}r x {n_layers}L -> target {target_hout_rows}r"
                    + (f" sharded/{n_gpus} GPUs ({h_proj['n_chunks_total']} chunks)" if n_gpus > 1 else "")
                ),
                "breakdown_s": {"fixed_io_s": round(h_proj["fixed_proj_s"], 2), "rows_compute_s": round(h_proj["rows_proj_s"], 2)},
            })
            # Refine sensitivity projection using measured full-trunk forward layer-read time from H_out
            if sens_probe_ctx is not None and hout_fwd_layer_read_s is not None and hout_fwd_layer_read_s > 0.0:
                s_ref = project_sensitivity_eta(
                    t_sens_s=sens_probe_ctx["t_sens_s"], probe_rows=sens_probe_ctx["probe_rows"],
                    probe_probes=sens_probe_ctx["probe_probes"], target_rows=sens_probe_ctx["target_rows"],
                    target_probes=sens_probe_ctx["target_probes"], n_gpus=n_gpus,
                    n_sens_passes=sens_probe_ctx["n_sens_passes"], is_moe=is_moe, is_cuda=is_cuda_probe,
                    seq_len=eff_seq_len, n_apps=n_apps, hidden_size=hidden_size,
                    model_weight_gb=model_weight_gb, host_ram_avail_gib=host_ram_avail_gib,
                    sensitivity_method=str(q_plan.get("sensitivity_method", "fisher")),
                    parsed_log=sens_probe_ctx["parsed_log"], measured_fwd_read_s=hout_fwd_layer_read_s,
                )
                stages_out[sens_stage_idx].update({
                    "scale_factor": round(s_ref["scale_factor"], 3),
                    "estimated_s": round(s_ref["estimated_s"], 2),
                    "low_s": round(s_ref["estimated_s"] * 0.80, 2),
                    "high_s": round(s_ref["estimated_s"] * 1.25, 2),
                    "breakdown_s": {"fixed_io_s": round(s_ref["fixed_proj_s"], 2), "compute_s": round(s_ref["compute_proj_s"], 2)},
                })
        else:
            if fused_hout_active:
                hout_mode, skip_reason = "fused", "fused into sensitivity backward pass (zero separate H_out pass)"
            else:
                hout_mode = "skipped"
                skip_reason = (
                    "skipped (MoE --fast-conversion uses one-sided rounding)"
                    if (is_moe and fast_conv) else "skipped (one-sided rounding or precomputed --hout)"
                )
            stages_out.append({
                "name": "hout", "active": False, "measured_probe_s": 0.0, "scale_factor": 0.0,
                "estimated_s": 0.0, "low_s": 0.0, "high_s": 0.0, "mode": hout_mode, "notes": skip_reason,
            })

        # ------------------------------------------------------------------
        # Stage 4: Convert Layer 0 (real driver --layers 0)
        # ------------------------------------------------------------------
        conv_stage = stage_map["convert"]
        conv_argv = _strip_flags(
            list(conv_stage["argv"]),
            val_flags=("--hout", "--hout-sums", "--calib-n"),
            bool_flags=("--keep-work", "--defer-work-cleanup", "--low-disk-noresume", "--hout-internal"),
        )
        layer0_out_dir = scratch_dir / "probe_layer0"
        layer0_work_dir = scratch_dir / "probe_layer0_work"
        convert_probe_rows = probe_hout_rows if hout_active else actual_probe_rows
        conv_argv = _replace_or_append_flag(conv_argv, "--text", str(probe_calib_dir))
        conv_argv = _replace_or_append_flag(conv_argv, "--out", str(layer0_out_dir))
        conv_argv = _replace_or_append_flag(conv_argv, "--work", str(layer0_work_dir))
        conv_argv = _replace_or_append_flag(conv_argv, "--device", probe_device)
        conv_argv = _replace_or_append_flag(conv_argv, "--calib-n", str(convert_probe_rows))
        conv_argv = _replace_or_append_flag(conv_argv, "--layers", "0")
        conv_argv.append("--keep-work")
        cpu_plain8_probe = probe_device == "cpu"
        if cpu_plain8_probe:
            orig_wm = _parse_str_flag(conv_argv, "--width-map")
            conv_argv = _strip_flags(
                conv_argv,
                val_flags=("--width-map", "--effort", "--code", "--role-code", "--starts"),
                bool_flags=("--allow-split-groups",),
            )
            conv_argv += ["--starts", "1"]
            if orig_wm and Path(orig_wm).is_file():
                wm_doc = json.loads(Path(orig_wm).read_text(encoding="utf-8"))
                wm_groups = {k: ("exact" if str(v).strip().lower() == "exact" else "8") for k, v in (wm_doc.get("groups") or {}).items()}
                cpu_wm_path = scratch_dir / "cpu_plain8_width_map.json"
                automap.write_width_map(dict(wm_doc, groups=wm_groups), cpu_wm_path)
                conv_argv += ["--width-map", str(cpu_wm_path)]
            else:
                from fitq.convert.settings import for_model as _for_model_settings

                _st_cpu = _for_model_settings(model_path, opts.get("model_settings"))
                for _r in _st_cpu.role_code_roles:
                    conv_argv += ["--role-code", f"{_r}=plain8"]
            warnings_all.append(
                "[convert] CPU-only probe: FITQ 2.0 trellis encoders require CUDA, ROCm, or Apple Silicon MPS; "
                "probed Layer 0 capture + FP64 Cholesky + plain8 rounding on CPU"
            )
        rounding_mode = _parse_str_flag(conv_stage["argv"], "--rounding", "twosided") or "twosided"
        if rounding_mode == "twosided":
            if hout_active or fused_hout_active:
                conv_argv += ["--hout", str(probe_hout_dir), "--hout-sums", "split"]
            else:
                ext_h = _parse_str_flag(conv_stage["argv"], "--hout")
                if ext_h:
                    conv_argv += ["--hout", ext_h]
                    ext_sums = _parse_str_flag(conv_stage["argv"], "--hout-sums")
                    if ext_sums:
                        conv_argv += ["--hout-sums", ext_sums]

        log(f"4/5 timing Layer 0 convert ({rounding_mode}, bits={q_plan['sizing']['bits']}, starts={q_plan['starts']} on {probe_device})...")
        t_conv_s, out_c, err_c = _run_probe_subprocess(
            "fitq.convert.driver", conv_argv, stage_name="convert",
            extra_env={**base_sub_env, "FITQ_CONV_PROF": "1"},
        )
        w_c, h_c = _extract_advisories(out_c + "\n" + err_c, stage_name="convert")
        warnings_all.extend(w_c)
        obs_hints.update(h_c)

        prof_sections: dict[str, dict[str, Any]] = {}
        prof_dir = layer0_work_dir / "prof"
        if prof_dir.is_dir():
            for pf in sorted(prof_dir.glob("lead_*.json")):
                try:
                    pdoc = json.loads(pf.read_text(encoding="utf-8"))
                    if isinstance(pdoc, dict) and isinstance(pdoc.get("sections"), dict):
                        prof_sections = pdoc["sections"]
                        break
                except (OSError, json.JSONDecodeError):
                    pass

        def _psec(key: str) -> float:
            ent = prof_sections.get(key)
            return float(ent.get("s", 0.0)) if isinstance(ent, dict) else 0.0

        cap_base_s, cap_hess_s = _psec("capture.base"), _psec("capture.hessians")
        cap_s = cap_base_s + cap_hess_s
        dense_round_s = _psec("dense.prep") + _psec("dense.round_items")
        expert_tap_s = _psec("experts.tap")
        expert_encode_s = _psec("experts.hessians") + _psec("experts.hout_blocks") + _psec("experts.prep") + _psec("experts.round_items")
        expert_round_s = expert_tap_s + expert_encode_s
        quant_layer_s = _psec("lead.quantise_layer")

        if "ingest" in stage_map:
            ing_c = stage_map["ingest"]["config"]
            target_base_r = int(ing_c.get("rows") or actual_probe_rows)
            target_cov_r = int(ing_c.get("extra_coverage_rows") or 0)
            target_long_r = int(ing_c.get("long_rows") or 0)
            target_long_s = int(ing_c.get("long_seq_len") or eff_seq_len)
        else:
            target_base_r = int(calib_meta.get("source_rows") or actual_probe_rows)
            target_cov_r, target_long_r, target_long_s = 0, 0, eff_seq_len
        target_cap_rows = float(target_base_r) + 0.5 * float(target_cov_r) + float(target_long_r) * (float(target_long_s) / float(max(1, eff_seq_len)))

        effort_lbl = str(q_plan.get("effort") or "1x")
        calib_bs_plan = _parse_int_flag(conv_stage["argv"], "--calib-bs", 8) or 8
        wm_ratios = compute_widthmap_layer_cost_ratios(
            info, auto_map_doc if auto_map_doc is not None else base_plan.get("width_map"),
            uniform_bits=opts.get("bits"), effort=effort_lbl, moe_keep=512, cpu_plain8_probe=cpu_plain8_probe,
        )
        warm_fwd_per_layer: float | None = None
        warm_fwd_ref_bs = 1
        if hout_fwd_row_s is not None and hout_fwd_row_s > 0.0:
            warm_fwd_per_layer = hout_fwd_row_s / float(max(1, n_apps))
            warm_fwd_ref_bs = 1
        elif sens_probe_ctx is not None and stages_out[sens_stage_idx].get("active"):
            s_cur = project_sensitivity_eta(
                t_sens_s=sens_probe_ctx["t_sens_s"], probe_rows=sens_probe_ctx["probe_rows"],
                probe_probes=sens_probe_ctx["probe_probes"], target_rows=sens_probe_ctx["target_rows"],
                target_probes=sens_probe_ctx["target_probes"], n_gpus=n_gpus,
                n_sens_passes=sens_probe_ctx["n_sens_passes"], is_moe=is_moe, is_cuda=is_cuda_probe,
                seq_len=eff_seq_len, n_apps=n_apps, hidden_size=hidden_size, model_weight_gb=model_weight_gb,
                host_ram_avail_gib=host_ram_avail_gib, parsed_log=sens_probe_ctx["parsed_log"],
            )
            if s_cur["fwd_compute_s"] > 0.0:
                warm_fwd_per_layer = s_cur["fwd_compute_s"] / float(max(1, sens_probe_ctx["probe_rows"] * n_apps))
                warm_fwd_ref_bs = int(s_cur["fwd_bs"])
        layer_read_per_l = (hout_fwd_layer_read_s / float(max(1, n_apps))) if (hout_fwd_layer_read_s and hout_fwd_layer_read_s > 0.0) else None

        c_proj = project_convert_eta(
            t_conv_s=t_conv_s, cap_base_s=cap_base_s, cap_hess_s=cap_hess_s, dense_round_s=dense_round_s,
            expert_tap_s=expert_tap_s, expert_encode_s=expert_encode_s, quant_layer_s=quant_layer_s,
            convert_probe_rows=convert_probe_rows, target_cap_rows=target_cap_rows, calib_bs=calib_bs_plan,
            seq_len=eff_seq_len, n_layers=n_layers, n_apps=n_apps, n_gpus=n_gpus, is_moe=is_moe,
            is_looped=is_looped, is_cuda=is_cuda_probe, predicted_disk_gb=predicted_disk_gb,
            model_weight_gb=model_weight_gb, n_experts=n_experts_info, top_k=top_k_info,
            dense_layer_mult=wm_ratios["dense_layer_mult"], expert_layer_mult=wm_ratios["expert_layer_mult"],
            head_to_l0_dense=wm_ratios["head_to_l0_dense"], warm_fwd_row_per_layer_s=warm_fwd_per_layer,
            warm_fwd_ref_bs=warm_fwd_ref_bs, measured_layer_read_per_layer_s=layer_read_per_l,
        )
        cap_est_s, round_est_s = c_proj["projected_capture_s"], c_proj["projected_round_s"]
        assembly_io_s, conv_est, conv_scale = c_proj["assembly_io_s"], c_proj["estimated_s"], c_proj["scale_factor"]
        cholesky_lbl = _resolve_cholesky_label(probe_info, probe_device, obs_hints)
        stages_out.append({
            "name": "convert", "active": True,
            "measured_probe_s": round(t_conv_s, 3), "scale_factor": round(conv_scale, 3),
            "estimated_s": round(conv_est, 2), "low_s": round(conv_est * 0.82, 2), "high_s": round(conv_est * 1.25, 2),
            "mode": f"{rounding_mode}, effort={effort_lbl}, starts={q_plan['starts']}, chol={cholesky_lbl}",
            "notes": (
                f"L0={t_conv_s:.2f}s (cap={cap_s:.2f}s, dense={dense_round_s:.2f}s, exp={expert_round_s:.2f}s) "
                f"-> {n_layers}L" + (f"/{n_gpus} GPUs" if n_gpus > 1 else "")
                + (f" + {assembly_io_s:.1f}s shard I/O" if assembly_io_s > 0.0 else "")
            ),
            "breakdown_s": {
                "layer0_capture_s": round(cap_s, 3), "layer0_capture_base_s": round(cap_base_s, 3),
                "layer0_capture_hess_s": round(cap_hess_s, 3), "layer0_dense_round_s": round(dense_round_s, 3),
                "layer0_expert_round_s": round(expert_round_s, 3), "layer0_expert_tap_s": round(expert_tap_s, 3),
                "projected_capture_s": round(cap_est_s, 3), "projected_round_s": round(round_est_s, 3),
                "assembly_io_s": round(assembly_io_s, 2),
                "dense_layer_mult": wm_ratios["dense_layer_mult"], "expert_layer_mult": wm_ratios["expert_layer_mult"],
            },
        })

        # ------------------------------------------------------------------
        # Stage 5: +0 B Healing (ONLY when --heal is passed)
        # ------------------------------------------------------------------
        if heal:
            log(f"5/5 timing +0 B heal probe (Layer 0 teacher + 2 steps on {probe_device})...")
            heal_stage_rec, heal_vram_plan, w_heal = _benchmark_heal_stage(
                model_dir=model_path, layer0_out_dir=layer0_out_dir, probe_calib_dir=probe_calib_dir,
                info=info, width_map=base_plan.get("width_map"), uniform_bits=opts.get("bits"),
                probe_device=probe_device, n_gpus=n_gpus, n_layers=n_layers, n_apps=n_apps,
                seq_len=eff_seq_len, has_personal=bool(opts.get("personalize")),
                trust_remote_code=trust_remote_code, predicted_disk_gb=predicted_disk_gb,
                model_weight_gb=model_weight_gb, host_table_gb=host_table_gb,
                hout_fwd_row_s=hout_fwd_row_s, hout_fwd_layer_read_s=hout_fwd_layer_read_s,
            )
            warnings_all.extend(w_heal)
            stages_out.append(heal_stage_rec)
        else:
            stages_out.append({
                "name": "heal", "active": False, "measured_probe_s": 0.0, "scale_factor": 0.0,
                "estimated_s": 0.0, "low_s": 0.0, "high_s": 0.0, "mode": "skipped",
                "notes": "not requested (pass --heal to include +0 B accuracy healing)",
            })

        total_est = sum(float(s["estimated_s"]) for s in stages_out if s["active"])
        total_low = sum(float(s["low_s"]) for s in stages_out if s["active"])
        total_high = sum(float(s["high_s"]) for s in stages_out if s["active"])

        # Deduplicate warnings preserving order
        dedup_warnings: list[str] = []
        seen_w: set[str] = set()
        for w in warnings_all:
            if w not in seen_w:
                seen_w.add(w)
                dedup_warnings.append(w)

        hw_summary = {
            "backend": probe_info.get("backend"),
            "device": probe_device,
            "gpus": gpus,
            "n_gpus": n_gpus,
            "gpu_names": [g.get("name") for g in (probe_info.get("gpus") or [])],
            "fp64_tier": probe_info.get("fp64_tier"),
            "cholesky_mode": cholesky_lbl,
            "host_ram_avail_gib": probe_info.get("host_ram_avail_gib"),
            "shm_free_gib": probe_info.get("shm_free_gib"),
            "disk_free_gib": probe_info.get("disk_free_gib"),
            "triton": bool((probe_info.get("packages") or {}).get("triton", False)),
            "fast_gdn": bool((probe_info.get("packages") or {}).get("fast_gdn", False)),
            "expert_offload_observed": bool(obs_hints.get("expert_offload_observed", False)),
        }

        result: dict[str, Any] = {
            "format": "fitq-time-probe/1",
            "model": str(model_path),
            "probe_rows": actual_probe_rows,
            "seq_len": eff_seq_len,
            "probe_elapsed_s": round(time.perf_counter() - t_total0, 2),
            "fast_conversion": fast_conv,
            "heal": bool(heal),
            "personalize": opts.get("personalize"),
            "stages": stages_out,
            "total_estimated_s": round(total_est, 2),
            "total_low_s": round(total_low, 2),
            "total_high_s": round(total_high, 2),
            "warnings": dedup_warnings,
            "hardware": hw_summary,
            "plan_summary": plan_summary,
        }
        if heal_vram_plan is not None:
            result["heal_vram_plan"] = heal_vram_plan
        return result
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)


def format_time_probe_table(result: dict[str, Any]) -> str:
    """Render a crisp, scannable plain-English stage-by-stage timing summary table."""
    hw = result.get("hardware") or {}
    gnames = hw.get("gpu_names") or []
    n_g = int(hw.get("n_gpus") or 1)
    dev_str = (
        f"{n_g}x {gnames[0]} ({hw.get('fp64_tier', '?')} FP64)"
        if gnames
        else f"{hw.get('device', 'cpu')} ({hw.get('backend', 'cpu')})"
    )
    lines = [
        f"FITQ 2.0 Real-Hardware Timing Probe (probe took {format_duration(float(result.get('probe_elapsed_s', 0.0)))})",
        "=" * 84,
        f"  Hardware:  {dev_str} | Cholesky: {hw.get('cholesky_mode', 'auto')} | "
        f"RAM avail: {hw.get('host_ram_avail_gib', '?')} GiB",
    ]
    if result.get("heal_vram_plan"):
        vp = result["heal_vram_plan"]
        lines.append(
            f"  Heal mode: {vp['weight_mode']} (q={vp['q_bytes_gib']:.1f} GiB, "
            f"est VRAM={vp['est_vram_gib']:.1f} GiB, est RAM={vp['est_host_ram_gib']:.1f} GiB, "
            f"micro_bs={vp['micro_bs']}, ckpt={vp['n_checkpointed_layers']}/{vp['n_layers']}L)"
        )
    lines.extend([
        "-" * 84,
        f"  {'Stage':13s} {'Status':8s} {'Probe':9s} {'Likely ETA':12s} {'Range':19s} {'Mode / Details'}",
        "-" * 84,
    ])
    for st in result.get("stages") or []:
        nm = str(st.get("name", ""))
        if st.get("active"):
            probe_s = format_duration(float(st.get("measured_probe_s", 0.0)))
            est_s = f"~{format_duration(float(st.get('estimated_s', 0.0)))}"
            rng_s = f"{format_duration(float(st.get('low_s', 0.0)))}-{format_duration(float(st.get('high_s', 0.0)))}"
            lines.append(f"  {nm:13s} {'active':8s} {probe_s:9s} {est_s:12s} {rng_s:19s} {st.get('mode', '')}")
        else:
            lines.append(f"  {nm:13s} {'skipped':8s} {'-':9s} {'-':12s} {'-':19s} {st.get('notes', 'skipped')}")
    tot_est = format_duration(float(result.get("total_estimated_s", 0.0)))
    tot_lo = format_duration(float(result.get("total_low_s", 0.0)))
    tot_hi = format_duration(float(result.get("total_high_s", 0.0)))
    lines.extend([
        "-" * 84,
        f"  {'TOTAL ETA':13s} {'':8s} {'':9s} {'~' + tot_est:12s} {tot_lo + '-' + tot_hi:19s}",
        "=" * 84,
    ])
    warns = result.get("warnings") or []
    if warns:
        lines.append("  Advisories / Warnings:")
        for w in warns:
            lines.append(f"    - {w}")
    return "\n".join(lines)
