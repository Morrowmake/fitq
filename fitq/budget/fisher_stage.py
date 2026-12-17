# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Preset wiring, stage builders, and allocator integration helpers for 1-Backward-Pass Fisher sensitivity.

Keeps ``fitq/quantize.py`` and ``fitq/budget/automap.py`` cohesive and well below the 2,050-line cap
while preserving frozen FITQ 1.0 behavior 100% untouched.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from fitq.budget.fisher_sens import (
    DEFAULT_EB_K0,
    DEFAULT_EXPERT_BETA,
    DEFAULT_REF_SPEC,
    DEFAULT_WITHIN_LAYER_MODE,
    FISHER_METHOD,
    FISHER_SENS_SCHEMA,
    VALID_WITHIN_LAYER_MODES,
    damp_expert_fisher_weights,
)

VALID_SENSITIVITY_METHODS: tuple[str, ...] = ("auto", "fisher", "legacy")

# Locked FITQ 2.0-dev 3-preset Fisher matrix (rows, probes):
#   - fast:     128 rows x P=2 probes + 1-sided H_in (skips H_out) + skips slow codes (fq1p5/2p5/4p5)
#   - balanced: 128 rows x P=4 probes + 2-sided H_out + all codes (default)
#   - max:      256 rows x P=4 probes + 2-sided H_out + 16x8K long rows + all codes
FISHER_PRESET_CONFIG: dict[str, tuple[int, int]] = {
    "fast": (128, 2),
    "balanced": (128, 4),
    "max": (256, 4),
}


def is_looped_architecture(
    info: dict[str, Any] | None,
    *,
    st: Any = None,
    model_dir: Path | str | None = None,
) -> bool:
    """Detect looped transformer architectures from inspected model metadata, adapter spec, or ``config.json``."""
    if isinstance(info, dict):
        lp = info.get("loop_passes")
        if isinstance(lp, dict):
            if any(int(v) > 1 for v in lp.values()):
                return True
        elif lp:
            return True
        n_apps = int(info.get("n_apps") or 0)
        n_layers = int(info.get("n_layers") or 0)
        if n_apps > n_layers > 0:
            return True
    arch_cfg = getattr(st, "arch", None) if st is not None else None
    if isinstance(arch_cfg, dict) and bool(arch_cfg.get("looped")):
        return True
    if model_dir is not None:
        cfg_p = Path(model_dir) / "config.json"
        if cfg_p.is_file():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cfg = {}
            if isinstance(cfg, dict):
                tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
                lc = tc.get("loop_config") if isinstance(tc.get("loop_config"), dict) else (
                    cfg.get("loop_config") if isinstance(cfg.get("loop_config"), dict) else {}
                )
                scopes = (tc, lc, cfg)
                pass_vals = [
                    int(d[k])
                    for d in scopes
                    for k in ("num_loop_passes", "loop_num_passes", "num_passes", "loop_count", "loop_repeat")
                    if k in d and d[k] is not None and not isinstance(d[k], bool)
                ]
                if any(v > 1 for v in pass_vals):
                    return True
                has_start = any(
                    d.get(k) is not None
                    for d in scopes
                    for k in ("loop_start_layer", "loop_layer_index_start")
                )
                if has_start and not any(v <= 1 for v in pass_vals):
                    return True
    return False


def resolve_sensitivity_method(
    raw_method: str | None,
    *,
    fitq_fmt: str = "2.0-dev",
    is_looped: bool = False,
    error_cls: type[Exception] = ValueError,
) -> str:
    """Resolve ``--sensitivity-method`` (``auto`` | ``fisher`` | ``legacy``) -> ``'fisher'`` or ``'legacy'``.

    On FITQ ``2.0-dev`` with ``auto``, looped architectures automatically fall back to ``legacy``
    (``2pt-fp32`` finite-step sensitivity) because fixed-router 1-backward Fisher cannot see
    multi-pass loop router-flip amplification; explicit ``--sensitivity-method fisher`` still overrides.
    """
    m = "auto" if raw_method is None else str(raw_method).strip().lower()
    if m not in VALID_SENSITIVITY_METHODS:
        raise error_cls(
            f"--sensitivity-method must be one of {VALID_SENSITIVITY_METHODS}, got {raw_method!r}"
        )
    if fitq_fmt == "1.0":
        if m == "fisher":
            raise error_cls(
                "--sensitivity-method fisher requires --format 2.0-dev (frozen FITQ 1.0 uses legacy 2pt-fp32)"
            )
        return "legacy"
    if m == "auto" and is_looped:
        return "legacy"
    return "fisher" if m in ("auto", "fisher") else "legacy"


def fisher_preset_rows_probes(preset: str) -> tuple[int, int]:
    """Return ``(max_rows, n_probes)`` for a FITQ 2.0-dev preset (``fast`` | ``balanced`` | ``max``)."""
    p = str(preset).strip().lower()
    return FISHER_PRESET_CONFIG.get(p, FISHER_PRESET_CONFIG["balanced"])


def detect_sensitivity_method(sensitivity_dir: Path | str | None) -> tuple[str | None, str | None]:
    """Inspect sensitivity JSON files in ``sensitivity_dir`` and return ``(method, within_layer_mode)``."""
    if sensitivity_dir is None:
        return None, None
    from fitq.budget.automap import _iter_sens_docs

    for _fp, doc in _iter_sens_docs(sensitivity_dir):
        method = doc.get("method")
        schema = doc.get("schema") or doc.get("format")
        if str(method or "").startswith(FISHER_METHOD) or schema == FISHER_SENS_SCHEMA:
            wlm = str(doc.get("within_layer_mode") or DEFAULT_WITHIN_LAYER_MODE).strip().lower()
            if wlm not in VALID_WITHIN_LAYER_MODES:
                wlm = DEFAULT_WITHIN_LAYER_MODE
            return FISHER_METHOD, wlm
    return None, None


def load_expert_fisher_weights(
    sensitivity_dir: Path | str | None,
    n_experts: int,
    *,
    beta: float = DEFAULT_EXPERT_BETA,
) -> dict[str, dict[int, list[float]]] | None:
    """Load Empirical-Bayes-shrunk direct per-expert Fisher weights ``{kind: {layer_int: [float, ...]}}``.

    Applies power damping ``w_e proportional to s_eb ** beta`` (default ``beta=0.5``, preventing
    unseen-domain over-specialization vs untempered ``1.0``) and normalizes each layer vector
    to mean ``1.0`` so it plugs directly into the global per-expert allocator without changing
    total layer scale.
    """
    if sensitivity_dir is None or int(n_experts) <= 1:
        return None
    from fitq.budget.automap import _iter_sens_docs

    out: dict[str, dict[int, list[float]]] = {"gate_up": {}, "down": {}}
    found = False
    for _fp, doc in _iter_sens_docs(sensitivity_dir):
        ef = doc.get("expert_fisher")
        if not isinstance(ef, dict):
            continue
        for kind in ("gate_up", "down"):
            by_l = ef.get(kind)
            if not isinstance(by_l, dict):
                continue
            for lk, vec in by_l.items():
                if not isinstance(vec, list) or len(vec) != int(n_experts):
                    continue
                try:
                    li = int(lk)
                    vals = [max(0.0, float(x)) for x in vec]
                except (TypeError, ValueError):
                    continue
                if not all(math.isfinite(x) for x in vals):
                    continue
                if sum(vals) <= 1e-18:
                    continue
                damped = damp_expert_fisher_weights(vals, beta=float(beta))
                out[kind][li] = damped.tolist()
                found = True
    return out if found else None


def build_fisher_sensitivity_stages(
    *,
    model_dir: Path,
    effective_text_dir: Path,
    work_dir: Path,
    effective_width_map: str | None,
    stage_device: str,
    gpus: list[str],
    preset: str,
    opts: dict[str, Any],
    offload_argv: list[str],
    eff_seq_len: int,
    seed_explicit: bool,
    seed_val: int,
    max_host_ram_bytes: int | None,
    per_expert_opt: bool | None,
    eff_allow_lowbit: bool,
    fitq_fmt: str,
    within_layer_mode: str = DEFAULT_WITHIN_LAYER_MODE,
    ref_spec: str = DEFAULT_REF_SPEC,
    eb_k0: float = DEFAULT_EB_K0,
) -> tuple[list[dict[str, Any]], str]:
    """Build FITQ 2.0-dev ``fisher_1bwd`` sensitivity + ``plan_map`` stages (single-GPU or multi-GPU shard-merge)."""
    from fitq.budget.solver import build_automap_kwargs

    sens_dir = work_dir / "sensitivity"
    max_rows, n_probes = fisher_preset_rows_probes(preset)

    def _fisher_cmd(out_p: Path, dev_s: str, extra: list[str] | None = None) -> list[str]:
        cmd = [
            "--model", str(model_dir),
            "--text", str(effective_text_dir),
            "--out", str(out_p),
            "--device", dev_s,
            "--format", fitq_fmt,
            "--max-rows", str(max_rows),
            "--max-tokens", str(int(eff_seq_len)),
            "--probes", str(n_probes),
            "--ref-spec", str(ref_spec),
            "--within-layer-mode", str(within_layer_mode),
            "--eb-k0", f"{float(eb_k0):g}",
        ]
        if seed_explicit:
            cmd += ["--seed", str(seed_val)]
        if max_host_ram_bytes is not None:
            cmd += ["--max-host-ram", str(max_host_ram_bytes)]
        if opts.get("single_node"):
            cmd.append("--single-node")
        if opts.get("model_settings"):
            cmd += ["--model-settings", str(opts["model_settings"])]
        if extra:
            cmd += list(extra)
        return cmd + list(offload_argv)

    sens_stage: dict[str, Any] = {
        "name": "sensitivity",
        "module": "fitq.budget.fisher_sens",
        "argv": _fisher_cmd(sens_dir, stage_device),
    }
    if len(gpus) > 1:
        n_g = len(gpus)
        shard_specs, shard_dirs = [], []
        for idx_g, gid in enumerate(gpus):
            sdir = sens_dir / f"shard_{idx_g}"
            shard_dirs.append(str(sdir))
            shard_specs.append({
                "gpu": gid,
                "out": str(sdir),
                "shard": f"{idx_g}/{n_g}",
                "argv": _fisher_cmd(sdir, "cuda:0", ["--shard", f"{idx_g}/{n_g}"]),
            })
        sens_stage["multi_gpu"] = {
            "mode": "shard_merge",
            "gpus": list(gpus),
            "shards": shard_specs,
            "merge_argv": ["--merge", *shard_dirs, "--out", str(sens_dir)],
        }

    plan_map_out = Path(effective_width_map) if effective_width_map else (work_dir / "auto_width_map.json")
    pm_bpw = (
        opts["bpw"]
        if (opts["bpw"] is not None or opts["target_gb"] is not None or opts["vram_gib"] is not None)
        else 4.0
    )
    plan_map_cfg = {
        **build_automap_kwargs(opts, bpw=pm_bpw, sensitivity_dir=str(sens_dir), allow_lowbit=eff_allow_lowbit),
        "model": str(model_dir),
        "out_map": str(plan_map_out),
        "out_result": str(work_dir / "plan_map_result.json"),
        "per_expert": per_expert_opt,
        "fitq_format": fitq_fmt,
    }
    plan_map_cfg.pop("alloc", None)
    pm_stage = {
        "name": "plan_map",
        "module": "fitq.budget.automap",
        "argv": ["--json-config", json.dumps(plan_map_cfg, sort_keys=True)],
        "config": plan_map_cfg,
    }
    return [sens_stage, pm_stage], str(plan_map_out)


def build_legacy_sensitivity_stages(
    *,
    model_dir: Path,
    effective_text_dir: Path,
    work_dir: Path,
    effective_width_map: str | None,
    stage_device: str,
    gpus: list[str],
    preset: str,
    opts: dict[str, Any],
    offload_argv: list[str],
    eff_probe_pair: str,
    seed_explicit: bool,
    seed_val: int,
    fitq_fmt: str,
    starts: int,
    sens_max_tokens_arg: str,
    stream_wave_size: str,
    max_host_ram_bytes: int | None,
    clean_shard: str,
    per_expert_opt: bool | None,
    eff_allow_lowbit: bool,
) -> tuple[list[dict[str, Any]], str]:
    """Build legacy 2pt-fp32 ``auto_sensitivity`` + ``plan_map`` stages (frozen FITQ 1.0 & opt-in legacy)."""
    from fitq.budget.solver import build_automap_kwargs

    sens_dir = work_dir / "sensitivity"

    def _sens_cmd(out_p: Path, dev_s: str, extra: list[str] | None = None) -> list[str]:
        cmd = [
            "--model", str(model_dir), "--text", str(effective_text_dir), "--out", str(out_p),
            "--device", dev_s, "--probe-pair", eff_probe_pair,
        ]
        if preset in ("balanced", "fast"):
            cmd += ["--max-rows", "16"]
        if seed_explicit:
            cmd += ["--seed", str(seed_val)]
        if fitq_fmt != "1.0":
            cmd += ["--format", fitq_fmt]
        if fitq_fmt == "2.0-dev" or starts != 1:
            cmd += ["--starts", str(starts)]
        if sens_max_tokens_arg != "1024":
            cmd += ["--max-tokens", sens_max_tokens_arg]
        if stream_wave_size != "auto":
            cmd += ["--stream-wave-size", stream_wave_size]
        if max_host_ram_bytes is not None:
            cmd += ["--max-host-ram", str(max_host_ram_bytes)]
        if opts.get("single_node"):
            cmd.append("--single-node")
        cmd += [*(extra or ()), "--route-rows", "auto"]
        if opts.get("model_settings"):
            cmd += ["--model-settings", str(opts["model_settings"])]
        return cmd + list(offload_argv)

    single_extra = (
        ["--clean-shard", clean_shard, "--clean-cache", str(sens_dir / "clean_cache")]
        if clean_shard not in ("auto", "off")
        else None
    )
    sens_stage: dict[str, Any] = {
        "name": "sensitivity",
        "module": "fitq.budget.auto_sensitivity",
        "argv": _sens_cmd(sens_dir, stage_device, single_extra),
    }
    if len(gpus) > 1:
        n_g = len(gpus)
        clean_cache_dir = sens_dir / "clean_cache"
        shard_specs, shard_dirs = [], []
        for idx_g, gid in enumerate(gpus):
            sdir = sens_dir / f"shard_{idx_g}"
            shard_dirs.append(str(sdir))
            shard_specs.append({
                "gpu": gid, "out": str(sdir), "shard": f"{idx_g}/{n_g}",
                "argv": _sens_cmd(sdir, "cuda:0", ["--shard", f"{idx_g}/{n_g}", "--clean-cache", str(clean_cache_dir)]),
            })
        sens_stage["multi_gpu"] = {
            "mode": "shard_merge", "gpus": list(gpus), "clean_cache_dir": str(clean_cache_dir),
            **({"clean_shard": "off"} if clean_shard == "off" else {}),
            "clean_argv": _sens_cmd(sens_dir, "cuda:0", ["--clean-cache", str(clean_cache_dir), "--clean-only"]),
            "shards": shard_specs, "merge_argv": ["--merge", *shard_dirs, "--out", str(sens_dir)],
        }

    plan_map_out = Path(effective_width_map) if effective_width_map else (work_dir / "auto_width_map.json")
    pm_bpw = (
        opts["bpw"]
        if (opts["bpw"] is not None or opts["target_gb"] is not None or opts["vram_gib"] is not None)
        else 4.0
    )
    plan_map_cfg = {
        **build_automap_kwargs(opts, bpw=pm_bpw, sensitivity_dir=str(sens_dir), allow_lowbit=eff_allow_lowbit),
        "model": str(model_dir), "out_map": str(plan_map_out),
        "out_result": str(work_dir / "plan_map_result.json"), "per_expert": per_expert_opt,
        **({"fitq_format": fitq_fmt} if fitq_fmt != "1.0" else {}),
    }
    plan_map_cfg.pop("alloc", None)
    pm_stage = {
        "name": "plan_map", "module": "fitq.budget.automap",
        "argv": ["--json-config", json.dumps(plan_map_cfg, sort_keys=True)], "config": plan_map_cfg,
    }
    return [sens_stage, pm_stage], str(plan_map_out)
