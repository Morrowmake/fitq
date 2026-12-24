# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""First-principles CLI UX helpers for ``fitq convert`` and ``fitq plan``.

Provides:
  - Human-friendly ``--size`` parsing (``14G``, ``14GB``, ``14GiB``, ``14``)
  - Format and legacy ``--quality`` normalization
  - Hardware-calibrated conversion ETA estimation (1/2 vs 1/64 FP64, ROCm, Apple MPS, multi-GPU)
  - Upfront Preflight Card and non-TTY-safe interactive confirmation for > 1 hr runs
  - FITQ 2.0 bitrate menu computation and rendering for ``fitq plan MODEL``
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import sys
from typing import Any

from fitq.convert.runtime.ux import _probe_free_disk_bytes, format_duration
from fitq.probe import probe_hardware

DEFAULT_FORMAT = "2.0-dev"
DEFAULT_PLAN_BITRATES: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
LOWBIT_WARN_BPW_20 = 1.5

_SIZE_GB_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")
_SIZE_TO_GB: dict[str, float] = {
    "": 1.0,
    "g": 1.0,
    "gb": 1.0,
    "gib": float(1 << 30) / 1e9,
    "m": 1e-3,
    "mb": 1e-3,
    "mib": float(1 << 20) / 1e9,
    "t": 1e3,
    "tb": 1e3,
    "tib": float(1 << 40) / 1e9,
}


def parse_size_gb(raw: str | float | int) -> float:
    """Parse ``--size`` / ``--target-gb`` spec (e.g. ``14G``, ``14GB``, ``14GiB``, ``14``) into decimal GB."""
    if isinstance(raw, bool):
        raise ValueError(f"--size {raw!r}: expected positive size like 14G or 14")
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"--size {raw!r}: must be a finite positive number")
        return val
    s = str(raw).strip()
    m = _SIZE_GB_RE.match(s)
    if not m:
        raise ValueError(f"--size {raw!r}: expected positive number with optional G/GB/GiB suffix (e.g. 14G)")
    val = float(m.group(1))
    unit = m.group(2).lower()
    if not math.isfinite(val) or val <= 0.0 or unit not in _SIZE_TO_GB:
        raise ValueError(f"--size {raw!r}: unsupported unit or non-positive value")
    return val * _SIZE_TO_GB[unit]


def normalize_format_arg(raw: str | None, *, default: str = DEFAULT_FORMAT) -> str:
    """Normalize FITQ 2.0 format identifier (``2.0`` / ``2.0-dev`` -> ``2.0-dev``)."""
    if raw is None or str(raw).strip() == "":
        return default
    s = str(raw).strip().lower()
    if s in ("2.0", "2.0-dev", "2"):
        return "2.0-dev"
    raise ValueError(f"unsupported format {raw!r}: FITQ 2.0 converter emits FITQ 2.0 only")


def estimate_convert_eta_seconds(
    *,
    kept_gpu_params: int,
    is_moe: bool,
    fast_conversion: bool = False,
    starts: int | None = None,
    n_gpus: int = 1,
    probe_info: dict[str, Any] | None = None,
    fitq_fmt: str = DEFAULT_FORMAT,
    n_experts: int = 0,
) -> dict[str, Any]:
    """Estimate conversion wall-clock time calibrated to hardware backend, FP64 tier, expert count, and GPU count.

    Calibrated from 1/2-FP64 datacenter GPU baselines (e.g. 4-GPU 35B 256-expert MoE: ~40-44 min
    with ``--fast-conversion`` [128x2 1-Bwd Fisher + 0 H_out + full 1x beams], ~60-68 min default
    [256x4 1-Bwd Fisher + 2-sided H_out + 1x beams]; Dense ``--fast-conversion`` keeps 2-sided H_out
    and 128x2 Fisher while switching to half-width beams) and 1/64-FP64 consumer/workstation ratios
    (with auto CPU-BLAS Cholesky active).
    """
    params_b = max(0.05, float(kept_gpu_params) / 1e9)
    n_exp = max(0, int(n_experts or 0))
    high_expert_moe = bool(is_moe and n_exp >= 64)
    # High-expert-count MoEs (>= 64 experts/layer) carry substantial per-expert Cholesky, LDLQ beam,
    # and capture/IPC overhead relative to low-expert MoEs or dense models.
    exp_mult = (1.0 + 0.70 * math.log2(float(n_exp) / 16.0)) if high_expert_moe else 1.0
    # Base single-card 1/2-FP64 datacenter GPU seconds for full sensitivity reference (starts=1 on FITQ 2.0)
    _ = fitq_fmt
    base_1gpu_s = (params_b * 160.0 * exp_mult) if is_moe else (params_b * 85.0)

    p_info = probe_info or {}
    backend = str(p_info.get("backend") or "cuda")
    fp64_tier = str(p_info.get("fp64_tier") or "1/2")
    if backend == "cpu":
        hw_mult = 12.0
    elif backend == "mps":
        hw_mult = 3.5
    elif backend == "rocm":
        hw_mult = 1.30
    elif fp64_tier == "1/64":
        hw_mult = 1.35 if is_moe else 1.60
    elif fp64_tier == "mixed":
        gpus_info = p_info.get("gpus") or ()
        has_low_fp64 = (not gpus_info) or any(
            bool(g.get("is_low_fp64")) or str(g.get("fp64_tier") or "") == "1/64"
            for g in gpus_info
        )
        hw_mult = (1.35 if is_moe else 1.60) if has_low_fp64 else 1.20
    else:
        hw_mult = 1.0

    ng = max(1, int(n_gpus))
    gpu_scale = 1.0 / (1.0 + 0.78 * float(ng - 1)) if backend in ("cuda", "rocm") else 1.0

    def _for_fast(is_fast: bool, st_override: int | None = None) -> float:
        eff_st = st_override if st_override is not None else 1
        st_mult = 1.0 if eff_st <= 1 else (1.20 if eff_st == 2 else 1.60)
        # Stage breakdown (Fisher sensitivity + 2-sided H_out + trellis convert):
        #   - MoE default             : fused 256x4 Fisher+H_out + full 1x beams (no separate H_out pass)
        #   - MoE --fast-conversion   : fused 128x2 Fisher+H_out + full 1x beams
        #   - Dense --fast-conversion : 2-sided H_out kept + half-width fast beams (~0.55x convert)
        if high_expert_moe:
            sens_s, hout_s, conv_s = (0.04, 0.0, 0.37) if is_fast else (0.12, 0.0, 0.37)
        elif is_moe:
            sens_s, hout_s, conv_s = (0.03, 0.0, 0.25) if is_fast else (0.10, 0.0, 0.25)
        else:
            sens_s, hout_s, conv_s = (0.0, 0.15, 0.22) if is_fast else (0.0, 0.15, 0.40)
        p_mult = sens_s + hout_s + conv_s * st_mult
        return max(15.0, base_1gpu_s * hw_mult * gpu_scale * p_mult)

    cur_s = _for_fast(bool(fast_conversion), st_override=starts)
    return {
        "seconds": round(cur_s, 1),
        "formatted": f"~{format_duration(cur_s)}",
        "eta_default": f"~{format_duration(_for_fast(False))}",
        "eta_fast_conversion": f"~{format_duration(_for_fast(True))}",
        "hw_multiplier": hw_mult,
        "fp64_tier": fp64_tier,
        "backend": backend,
    }


def format_convert_preflight_card(
    plan: dict[str, Any],
    *,
    info: dict[str, Any] | None = None,
    probe_info: dict[str, Any] | None = None,
    eta_info: dict[str, Any] | None = None,
    calib_desc: str | None = None,
) -> str:
    """Render the plain-English upfront Preflight Card printed before Stage 0 starts."""
    info = info or {}
    p_info = probe_info if probe_info is not None else probe_hardware(target_path=plan.get("out"))
    sizing = plan.get("sizing") or {}
    am = plan.get("auto_width_map") or {}
    fitq_fmt = str(plan.get("fitq_format") or DEFAULT_FORMAT)
    fmt_hdr = "FITQ 2.0" if fitq_fmt == "2.0-dev" else f"FITQ {fitq_fmt}"

    model_name = Path(str(plan.get("model") or "model")).name
    n_layers = int(info.get("n_layers") or am.get("n_layers") or 0)
    n_exp = int(info.get("n_experts") or 0)
    has_tbl = bool(info.get("has_table") or am.get("has_table"))
    arch_parts: list[str] = ["MoE" if plan.get("moe") else "Dense"]
    if n_layers > 0:
        arch_parts.append(f"{n_layers}L x {n_exp}E" if (plan.get("moe") and n_exp > 0) else f"{n_layers}L")
    if plan.get("looped"):
        arch_parts.append("looped")
    if has_tbl:
        arch_parts.append("host tables")
    model_line = f"{model_name} ({' · '.join(arch_parts)})"

    gpus = [str(g) for g in (plan.get("gpus") or ())]
    p_gpus = p_info.get("gpus") or []
    backend = str(p_info.get("backend") or "cpu")
    fp64_tier = str(p_info.get("fp64_tier") or "unknown")
    if gpus and p_gpus:
        by_id = {str(g.get("id")): g for g in p_gpus}
        sel = [by_id[g] for g in gpus if g in by_id] or p_gpus[: len(gpus)]
        g0 = sel[0]
        is_uni_gpu = bool(g0.get("unified_memory") or p_info.get("unified_memory"))
        if isinstance(g0.get("vram_total_gib"), (int, float)):
            v_str = f"{g0['vram_total_gib']:.0f} GiB unified" if is_uni_gpu else f"{g0['vram_total_gib']:.0f} GiB"
        else:
            v_str = "unified" if is_uni_gpu else "?"
        tier_s = (
            "1/2 FP64 datacenter"
            if fp64_tier == "1/2"
            else (
                "1/64 FP64 workstation/consumer"
                if fp64_tier == "1/64"
                else ("mixed FP64 tiers" if fp64_tier == "mixed" else fp64_tier)
            )
        )
        hw_line = f"{len(gpus)}x {g0.get('name', 'GPU')} ({v_str} · {tier_s})"
    elif backend == "mps" and p_gpus:
        g0 = p_gpus[0]
        v_str = f"{g0['vram_total_gib']:.0f} GiB unified" if isinstance(g0.get("vram_total_gib"), (int, float)) else "unified"
        hw_line = f"{g0.get('name', 'Apple Silicon MPS')} ({v_str})"
    else:
        hw_line = f"{str(plan.get('device') or backend).upper()} ({p_info.get('cpu_count', '?')} CPU cores)"

    ram_t, ram_a = p_info.get("host_ram_total_gib"), p_info.get("host_ram_avail_gib")
    is_unified_mem = bool(p_info.get("unified_memory") or backend == "mps")
    ram_lbl = "unified RAM" if is_unified_mem else "RAM"
    ram_s = f"{ram_a:.0f}/{ram_t:.0f} GiB {ram_lbl}" if (ram_t is not None and ram_a is not None) else f"{ram_lbl} ?"
    shm_f = p_info.get("shm_free_gib")
    shm_s = f"{shm_f:.0f} GiB /dev/shm" if shm_f is not None else "/dev/shm off"
    out_dir = Path(str(plan.get("out") or "."))
    disk_b = _probe_free_disk_bytes(out_dir)
    disk_s = f"{disk_b / 1e9:.0f} GB disk free" if disk_b is not None else "disk ?"
    mem_line = f"{ram_s} · {shm_s} · {disk_s}"

    bpw_val = (
        sizing.get("final_bpw")
        if sizing.get("final_bpw") is not None
        else (sizing.get("predicted_bpw") or sizing.get("target_bpw") or sizing.get("bits"))
    )
    bpw_s = f"{float(bpw_val):.2f} bpw" if bpw_val is not None else "custom map"
    fast_conv = bool(plan.get("fast_conversion", False))
    tags: list[str] = [bpw_s]
    if plan.get("personalize_sha256"):
        tags.append("personalized")
    if plan.get("max_expert_codes_per_layer") == 1:
        tags.append("uniform-experts")
    if fast_conv:
        tags.append("fast-conversion")
    tags.append("FITQ 2.0")
    target_line = " · ".join(tags)

    gpu_gb = sizing.get("gpu_weights_gb") or am.get("gpu_weights_gb")
    tbl_gb = float(sizing.get("host_table_gb") or am.get("host_table_gb") or 0.0)
    disk_gb = sizing.get("disk_gb") or sizing.get("predicted_gb") or am.get("disk_gb")
    if gpu_gb is None and disk_gb is not None:
        gpu_gb = max(0.0, float(disk_gb) - tbl_gb)
    elif gpu_gb is None and plan.get("total_params"):
        gpu_gb = float(plan["total_params"]) * (float(bpw_val or 4.0) / 8.0) * 1.04 / 1e9
        disk_gb = gpu_gb + tbl_gb
    if gpu_gb is not None:
        gpu_gib = float(gpu_gb) * 1e9 / float(1 << 30)
        if tbl_gb > 0.0:
            tbl_mode = str(plan.get("table") or "int8row")
            out_line = f"{gpu_gib:.1f} GiB ({float(gpu_gb):.1f} GB) GPU weights + {tbl_gb:.1f} GB host tables ({tbl_mode})"
        else:
            out_line = f"{gpu_gib:.1f} GiB ({float(gpu_gb):.1f} GB) GPU weights"
    else:
        out_line = "calculated during conversion"

    shard_gb = float(plan.get("shard_gb") or 0.0)
    if shard_gb > 0.0:
        n_est = max(1, int(math.ceil((float(disk_gb or 0.0) * 1e9 / float(1 << 30)) / shard_gb)))
        shard_line = f"{shard_gb:g} GiB shards (~{n_est} safetensors files, HF/Xet ready)"
    else:
        shard_line = "Single shard (model.safetensors)"

    calib_line = calib_desc or "Built-in 7-domain pack (offline)"

    if eta_info is None:
        kept_gpu_p = int(am.get("kept_gpu_params") or plan.get("total_params") or 0)
        eta_info = estimate_convert_eta_seconds(
            kept_gpu_params=kept_gpu_p,
            is_moe=bool(plan.get("moe")),
            n_experts=n_exp,
            fast_conversion=fast_conv,
            starts=plan.get("starts"),
            n_gpus=max(1, len(gpus)),
            probe_info=p_info,
            fitq_fmt=fitq_fmt,
        )
    tip_parts = []
    if not fast_conv:
        tip_parts.append(f"--fast-conversion ({eta_info['eta_fast_conversion']})")
    elif plan.get("moe"):
        tip_parts.append(f"default 2-sided H_out + full Fisher ({eta_info['eta_default']})")
    else:
        tip_parts.append(f"default full beams ({eta_info['eta_default']})")

    sep = "-" * 64
    lines = [
        f"{fmt_hdr} · Preflight Check",
        sep,
        f"  Model     : {model_line}",
        f"  Hardware  : {hw_line}",
        f"  Memory    : {mem_line}",
        f"  Target    : {target_line}",
        f"  Output    : {out_line}",
        f"  Sharding  : {shard_line}",
        f"  Calib     : {calib_line}",
        f"  Est. time : {eta_info['formatted']} on this hardware",
    ]
    if tip_parts:
        lines.append(f"              Tip: {' · '.join(tip_parts)}")
    if disk_b is not None and disk_gb is not None and float(disk_gb) > 0.0:
        rec_mult = 1.15 if plan.get("low_disk") else 2.25
        rec_gb = float(disk_gb) * rec_mult
        if disk_b / 1e9 < rec_gb:
            lines.append(
                f"  WARNING   : {disk_b / 1e9:.1f} GB free < ~{rec_gb:.1f} GB recommended "
                "(pass --low-disk-noresume or move --work)"
            )
    lines.append(sep)
    return "\n".join(lines)


def confirm_long_run(
    eta_seconds: float,
    *,
    yes: bool = False,
    threshold_seconds: float = 3600.0,
    stdin=None,
    stderr=None,
) -> bool:
    """Prompt for confirmation on interactive TTY when estimated runtime > 1 hr (auto-proceeds with --yes or non-TTY)."""
    if yes or float(eta_seconds) <= float(threshold_seconds):
        return True
    in_s = sys.stdin if stdin is None else stdin
    err_s = sys.stderr if stderr is None else stderr
    try:
        if not in_s.isatty():
            return True
    except Exception:
        return True
    try:
        err_s.write("Proceed? [Y/n] ")
        err_s.flush()
        ans = in_s.readline()
    except (EOFError, KeyboardInterrupt, OSError):
        return False
    cleaned = ans.strip().lower()
    return cleaned in ("", "y", "yes")


def compute_bitrate_menu(
    model_dir: Path | str,
    opts: dict[str, Any],
    *,
    bitrates: tuple[float, ...] = DEFAULT_PLAN_BITRATES,
    probe_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a FITQ 2.0 (or 1.0) bitrate menu with GPU weights, host tables, disk size, and calibrated ETAs."""
    from fitq.budget import automap
    from fitq.budget.solver import build_automap_kwargs

    model_path = Path(model_dir)
    fitq_fmt = str(opts.get("fmt") or DEFAULT_FORMAT)
    p_info = probe_info if probe_info is not None else probe_hardware()
    n_gpus = max(1, int(p_info.get("gpu_count") or 1))
    rows: list[dict[str, Any]] = []
    meta_summary: dict[str, Any] | None = None

    for bpw in bitrates:
        sub_opts = {**opts, "bpw": float(bpw)}
        kw = build_automap_kwargs(sub_opts, bpw=float(bpw))
        gen = automap.generate(model_path, **kw)
        s = gen["summary"]
        if meta_summary is None:
            meta_summary = s
        kept_gpu_p = int(s.get("kept_gpu_params") or s.get("total_params") or 0)
        is_moe_s = bool(s.get("is_moe"))
        n_exp_s = int(s.get("n_experts") or 0)
        eta_def = estimate_convert_eta_seconds(
            kept_gpu_params=kept_gpu_p,
            is_moe=is_moe_s,
            n_experts=n_exp_s,
            fast_conversion=False,
            n_gpus=n_gpus,
            probe_info=p_info,
            fitq_fmt=fitq_fmt,
        )
        eta_fast = estimate_convert_eta_seconds(
            kept_gpu_params=kept_gpu_p,
            is_moe=is_moe_s,
            n_experts=n_exp_s,
            fast_conversion=True,
            n_gpus=n_gpus,
            probe_info=p_info,
            fitq_fmt=fitq_fmt,
        )
        gpu_gb = float(s.get("gpu_weights_gb", s["disk_gb"]))
        rows.append({
            "bpw": float(bpw),
            "predicted_bpw": float(s["predicted_bpw"]),
            "final_bpw": float(s["final_bpw"]) if s.get("final_bpw") is not None else round(float(s["predicted_bpw"]), 2),
            "gpu_weights_gb": round(gpu_gb, 2),
            "gpu_weights_gib": round(gpu_gb * 1e9 / float(1 << 30), 2),
            "host_table_gb": round(float(s.get("host_table_gb", 0.0)), 2),
            "disk_gb": round(float(s["disk_gb"]), 2),
            "code_shares": s["code_shares"],
            "eta_default": eta_def["eta_default"],
            "eta_fast_conversion": eta_fast["eta_fast_conversion"],
            "eta_default_s": eta_def["seconds"],
            "eta_fast_conversion_s": eta_fast["seconds"],
        })

    return {
        "format": "fitq-plan-bitrate-menu/1",
        "fitq_format": fitq_fmt,
        "model": str(model_path),
        "is_moe": bool(meta_summary["is_moe"]) if meta_summary else False,
        "n_layers": int(meta_summary["n_layers"]) if meta_summary else 0,
        "total_params": int(meta_summary["total_params"]) if meta_summary else 0,
        "kept_gpu_params": int(meta_summary.get("kept_gpu_params", 0)) if meta_summary else 0,
        "has_table": bool(meta_summary.get("has_table", False)) if meta_summary else False,
        "table_mode": meta_summary.get("table_mode") if meta_summary else None,
        "hardware": {
            "backend": p_info.get("backend"),
            "gpu_count": p_info.get("gpu_count"),
            "fp64_tier": p_info.get("fp64_tier"),
        },
        "rows": rows,
    }


def format_bitrate_menu(menu: dict[str, Any]) -> str:
    """Render a crisp FITQ 2.0 bitrate menu table."""
    fmt_lbl = "FITQ 2.0"
    arch = "MoE" if menu.get("is_moe") else "Dense"
    model_name = Path(str(menu.get("model") or "model")).name
    gpu_b = float(menu.get("kept_gpu_params") or menu.get("total_params") or 0) / 1e9
    has_tbl = bool(menu.get("has_table"))
    hw = menu.get("hardware") or {}
    hw_tag = f"{hw.get('gpu_count', 0)}x {str(hw.get('backend', 'cpu')).upper()} ({hw.get('fp64_tier', 'cpu')})"

    lines = [
        f"{fmt_lbl} Bitrate Plan — {model_name} ({arch}, {menu.get('n_layers', 0)}L, {gpu_b:.2f}B GPU params)",
        f"  Hardware estimate basis: {hw_tag}",
        "=" * 84,
    ]
    if has_tbl:
        lines.append(
            f"  {'Target':>8s} | {'GPU Weights':>14s} | {'Host Tables':>11s} | {'Total Disk':>10s} | {'ETA (std / fast)':>18s}"
        )
    else:
        lines.append(
            f"  {'Target':>8s} | {'GPU Weights':>14s} | {'Total Disk':>10s} | {'ETA (std / fast)':>18s}"
        )
    lines.append("-" * 84)
    for r in menu.get("rows") or ():
        gpu_s = f"{r['gpu_weights_gib']:5.2f} GiB"
        eta_s = f"{r['eta_default']} / {r['eta_fast_conversion']}"
        if has_tbl:
            lines.append(
                f"  {r['bpw']:4.1f} bpw | {gpu_s:>14s} | {r['host_table_gb']:8.2f} GB | "
                f"{r['disk_gb']:7.2f} GB | {eta_s:>18s}"
            )
        else:
            lines.append(
                f"  {r['bpw']:4.1f} bpw | {gpu_s:>14s} | {r['disk_gb']:7.2f} GB | {eta_s:>18s}"
            )
    tbl_hint = " --table fq6" if has_tbl else ""
    lines.extend([
        "=" * 84,
        f"Convert with: fitq convert {menu['model']} ./out --bpw 3.5{tbl_hint}   (or --size 14G, --personalize sessions.jsonl, --fast-conversion)",
    ])
    return "\n".join(lines)
