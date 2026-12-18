# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Stage builders and allocator integration helpers for 1-Backward-Pass Fisher sensitivity.

Keeps ``fitq/quantize.py`` and ``fitq/budget/automap.py`` cohesive and well below the 2,050-line cap
while preserving frozen FITQ 1.0 behavior 100% untouched.
"""
from __future__ import annotations

import json
import math
import os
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

VALID_SENSITIVITY_METHODS: tuple[str, ...] = ("auto", "fisher", "hybrid", "legacy")
LOOPED_HYBRID_METHOD: str = "looped_qbg_fisher_hybrid"
DEFAULT_LOOPED_HYBRID_DEPTH_BETA: float = 0.8

# FITQ 2.0-dev 1-Bwd Fisher rows x probes configuration (default: 256 rows x P=4 probes
# so modern multi-turn/tool calibration corpora with ~40% assistant-scored tokens still deliver
# >= 140K scored tokens and >= 18 rows per low-weight domain; --fast-conversion / fast uses 128 x 2).
FISHER_QUALITY_CONFIG: dict[str, tuple[int, int]] = {
    "standard": (256, 4),
    "balanced": (256, 4),
    "max": (256, 4),
    "fast": (128, 2),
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
    """Resolve ``--sensitivity-method`` (``auto`` | ``fisher`` | ``hybrid`` | ``legacy``).

    On FITQ ``2.0-dev`` with ``auto``:
      - Non-looped architectures use ``fisher`` (1-backward-pass Hutchinson-Fisher).
      - Looped architectures automatically select ``hybrid`` (QBG-16 direct finite-step forward +
        1-backward-pass Fisher, capturing multi-pass loop amplification in ~2-3 min on 4 GPUs);
        explicit ``--sensitivity-method legacy`` or ``--sensitivity-method fisher`` still overrides.
    """
    m = "auto" if raw_method is None else str(raw_method).strip().lower()
    if m not in VALID_SENSITIVITY_METHODS:
        raise error_cls(
            f"--sensitivity-method must be one of {VALID_SENSITIVITY_METHODS}, got {raw_method!r}"
        )
    if fitq_fmt == "1.0":
        if m in ("fisher", "hybrid"):
            raise error_cls(
                f"--sensitivity-method {m} requires --format 2.0-dev (frozen FITQ 1.0 uses legacy 2pt-fp32)"
            )
        return "legacy"
    if m == "auto":
        return "hybrid" if is_looped else "fisher"
    return m


def fisher_rows_probes(quality: str = "standard", *, fast_conversion: bool = False) -> tuple[int, int]:
    """Return ``(max_rows, n_probes)`` for FITQ 2.0-dev 1-Bwd Fisher (default ``256 x 4``, ``--fast-conversion`` ``128 x 4``)."""
    q = str(quality).strip().lower()
    if fast_conversion and q in ("standard", "balanced"):
        return (128, 4)
    return FISHER_QUALITY_CONFIG.get(q, FISHER_QUALITY_CONFIG["standard"])


def detect_sensitivity_method(sensitivity_dir: Path | str | None) -> tuple[str | None, str | None]:
    """Inspect sensitivity JSON files in ``sensitivity_dir`` and return ``(method, within_layer_mode)``."""
    if sensitivity_dir is None:
        return None, None
    from fitq.budget.automap import _iter_sens_docs

    for _fp, doc in _iter_sens_docs(sensitivity_dir):
        method = str(doc.get("method") or "")
        schema = doc.get("schema") or doc.get("format")
        if method == LOOPED_HYBRID_METHOD or method.startswith("looped_qbg_fisher"):
            wlm = str(doc.get("within_layer_mode") or DEFAULT_WITHIN_LAYER_MODE).strip().lower()
            if wlm not in VALID_WITHIN_LAYER_MODES:
                wlm = DEFAULT_WITHIN_LAYER_MODE
            return LOOPED_HYBRID_METHOD, wlm
        if method.startswith(FISHER_METHOD) or schema == FISHER_SENS_SCHEMA:
            wlm = str(doc.get("within_layer_mode") or DEFAULT_WITHIN_LAYER_MODE).strip().lower()
            if wlm not in VALID_WITHIN_LAYER_MODES:
                wlm = DEFAULT_WITHIN_LAYER_MODE
            return FISHER_METHOD, wlm
    return None, None


def detect_default_depth_beta(sensitivity_dir: Path | str | None, sens_method: str | None = None) -> float:
    """Return default routed-expert depth-rebalance beta for a sensitivity directory/method."""
    if sensitivity_dir is not None:
        from fitq.budget.automap import _iter_sens_docs

        for _fp, doc in _iter_sens_docs(sensitivity_dir):
            raw_b = doc.get("default_depth_rebalance_beta")
            if isinstance(raw_b, (int, float)) and not isinstance(raw_b, bool) and math.isfinite(float(raw_b)):
                return float(raw_b)
    if sens_method == LOOPED_HYBRID_METHOD:
        return DEFAULT_LOOPED_HYBRID_DEPTH_BETA
    if sens_method == FISHER_METHOD:
        return 0.0
    return 1.2


def load_unshrunk_expert_fisher(
    sensitivity_dir: Path | str | None,
    n_experts: int,
) -> dict[str, dict[int, list[float]]] | None:
    """Load true unshrunk per-expert Fisher vectors (exact 0.0 on experts with 0 hits).

    Prefers ``expert_fisher.by_domain`` (pre-EB-shrinkage per-domain Fisher) masked by
    ``hits_by_domain``/``route_counts`` when present so unseen experts are NOT inflated to the
    active-expert mean. Falls back to ``expert_fisher[kind][layer]`` only for minimal fixtures
    that omit per-domain tables.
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
        by_dom_all = ef.get("by_domain") if isinstance(ef.get("by_domain"), dict) else None
        hits_src = ef.get("hits_by_domain") if isinstance(ef.get("hits_by_domain"), dict) else doc.get("route_counts")
        if not isinstance(hits_src, dict):
            hits_src = None
        for kind in ("gate_up", "down"):
            by_l = ef.get(kind)
            if not isinstance(by_l, dict):
                continue
            bd_kind = by_dom_all.get(kind) if isinstance(by_dom_all, dict) else None
            for lk, vec in by_l.items():
                if not isinstance(vec, list) or len(vec) != int(n_experts):
                    continue
                try:
                    li = int(lk)
                except (TypeError, ValueError):
                    continue
                vals: list[float] | None = None
                if isinstance(bd_kind, dict):
                    dom_vecs: list[list[float]] = []
                    for _d, d_by_l in sorted(bd_kind.items()):
                        if isinstance(d_by_l, dict) and isinstance(d_by_l.get(lk), list) and len(d_by_l[lk]) == int(n_experts):
                            try:
                                dv = [max(0.0, float(x)) for x in d_by_l[lk]]
                            except (TypeError, ValueError):
                                continue
                            if all(math.isfinite(x) for x in dv):
                                dom_vecs.append(dv)
                    if dom_vecs:
                        n_d = float(len(dom_vecs))
                        vals = [sum(dv[e] for dv in dom_vecs) / n_d for e in range(int(n_experts))]
                if vals is None:
                    try:
                        vals = [max(0.0, float(x)) for x in vec]
                    except (TypeError, ValueError):
                        continue
                # Explicitly zero experts with 0 recorded hits in this workload
                if isinstance(hits_src, dict):
                    tot_h = [0.0] * int(n_experts)
                    has_h = False
                    for _d, d_by_l in hits_src.items():
                        if isinstance(d_by_l, dict) and isinstance(d_by_l.get(lk), list) and len(d_by_l[lk]) == int(n_experts):
                            try:
                                hv = [max(0.0, float(x)) for x in d_by_l[lk]]
                            except (TypeError, ValueError):
                                continue
                            for e in range(int(n_experts)):
                                tot_h[e] += hv[e]
                            has_h = True
                    if has_h:
                        vals = [vals[e] if tot_h[e] > 0.0 else 0.0 for e in range(int(n_experts))]
                if not all(math.isfinite(x) for x in vals) or sum(vals) <= 1e-18:
                    continue
                out[kind][li] = vals
                found = True
    return out if found else None


def load_raw_expert_fisher(
    sensitivity_dir: Path | str | None,
    n_experts: int,
) -> dict[str, dict[int, list[float]]] | None:
    """Load raw non-negative per-expert Fisher vectors ``{kind: {layer_int: [float, ...]}}``."""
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
                if not all(math.isfinite(x) for x in vals) or sum(vals) <= 1e-18:
                    continue
                out[kind][li] = vals
                found = True
    return out if found else None


def load_expert_fisher_weights(
    sensitivity_dir: Path | str | None,
    n_experts: int,
    *,
    beta: float = DEFAULT_EXPERT_BETA,
    scoring_mode: str = "blended",
) -> dict[str, dict[int, list[float]]] | None:
    """Load direct per-expert Fisher weights ``{kind: {layer_int: [float, ...]}}``.

    ``scoring_mode`` selects the per-expert scoring rule:
      - ``'blended'`` (default): floored-frequency x equal-domain per-hit Fisher
        (``max(hits_norm, 0.75)^0.25 * (Fisher_per_hit_eqdom_eb)^0.5``, inner EB ``k0/D`` + outer EB
        ``k0=64``). Uses precomputed ``blended_weights`` if stored, else computes directly from
        ``by_domain`` + ``hits_by_domain``/``route_counts``; falls back to usage-weighted damping on
        legacy minimal sensitivity files without per-domain tables.
      - ``'usage_weighted'`` (used by ``--personalize``): Empirical-Bayes-shrunk usage-weighted
        Fisher damped by ``beta`` (default ``0.5``).
      - ``'uniform'`` (used by ``--max-expert-codes 1``): returns ``None`` so experts stay uniform per layer.
    """
    if sensitivity_dir is None or int(n_experts) <= 1 or scoring_mode == "uniform":
        return None
    from fitq.budget.automap import _iter_sens_docs
    from fitq.budget.modes import compute_blended_expert_weights, compute_pure_per_hit_expert_weights

    env_mode = os.environ.get("FITQ_EXPERT_SCORING_MODE", "").strip().lower()
    eff_mode = env_mode if (env_mode and str(scoring_mode).strip().lower() == "blended") else str(scoring_mode).strip().lower()
    use_blended = eff_mode == "blended"
    use_pure_per_hit = eff_mode == "pure_per_hit"
    out: dict[str, dict[int, list[float]]] = {"gate_up": {}, "down": {}}
    found = False
    for _fp, doc in _iter_sens_docs(sensitivity_dir):
        ef = doc.get("expert_fisher")
        if not isinstance(ef, dict):
            continue
        doc_override = str(ef.get("scoring_mode") or "").strip().lower()
        k0_doc = float(ef.get("eb_k0", DEFAULT_EB_K0))
        blended_tbl = ef.get("blended_weights") if isinstance(ef.get("blended_weights"), dict) else None
        direct_tbl = ef.get("direct_weights") if isinstance(ef.get("direct_weights"), dict) else None
        by_dom_all = ef.get("by_domain") if isinstance(ef.get("by_domain"), dict) else None
        hits_src = ef.get("hits_by_domain") if isinstance(ef.get("hits_by_domain"), dict) else doc.get("route_counts")
        if not isinstance(hits_src, dict):
            hits_src = None
        for kind in ("gate_up", "down"):
            by_l = ef.get(kind)
            if not isinstance(by_l, dict):
                continue
            bl_kind = blended_tbl.get(kind) if (use_blended and isinstance(blended_tbl, dict)) else None
            dir_kind = direct_tbl.get(kind) if (doc_override == "direct_override" and isinstance(direct_tbl, dict)) else None
            bd_kind = by_dom_all.get(kind) if ((use_blended or use_pure_per_hit) and isinstance(by_dom_all, dict)) else None
            for lk, vec in by_l.items():
                if not isinstance(vec, list) or len(vec) != int(n_experts):
                    continue
                try:
                    li = int(lk)
                except (TypeError, ValueError):
                    continue
                if doc_override == "direct_override":
                    if not (isinstance(dir_kind, dict) and isinstance(dir_kind.get(lk), list) and len(dir_kind[lk]) == int(n_experts)):
                        raise FisherSensitivityError(
                            f"expert_fisher.scoring_mode='direct_override' missing valid direct_weights[{kind!r}][{lk!r}]"
                        )
                    dvals = [max(0.0, float(x)) for x in dir_kind[lk]]
                    if not (dvals and all(math.isfinite(x) for x in dvals) and sum(dvals) > 1e-18):
                        raise FisherSensitivityError(
                            f"expert_fisher.scoring_mode='direct_override' has invalid/zero direct_weights[{kind!r}][{lk!r}]"
                        )
                    mu_d = sum(dvals) / float(len(dvals))
                    out[kind][li] = [x / mu_d for x in dvals]
                    found = True
                    continue
                if use_pure_per_hit and isinstance(bd_kind, dict) and isinstance(hits_src, dict):
                    dom_f_p: dict[str, list[float]] = {}
                    dom_h_p: dict[str, list[float]] = {}
                    for d, d_by_l in hits_src.items():
                        if isinstance(d_by_l, dict) and isinstance(d_by_l.get(lk), list) and len(d_by_l[lk]) == int(n_experts):
                            dom_h_p[str(d)] = d_by_l[lk]
                    for d, d_by_l in bd_kind.items():
                        if isinstance(d_by_l, dict) and isinstance(d_by_l.get(lk), list) and len(d_by_l[lk]) == int(n_experts):
                            dom_f_p[str(d)] = d_by_l[lk]
                    if dom_f_p and dom_h_p:
                        w_pph = compute_pure_per_hit_expert_weights(
                            dom_f_p, dom_h_p, n_experts=int(n_experts), k0=k0_doc, fisher_beta=float(beta),
                        )
                        out[kind][li] = w_pph.tolist()
                        found = True
                        continue
                if use_blended:
                    if isinstance(bl_kind, dict) and isinstance(bl_kind.get(lk), list) and len(bl_kind[lk]) == int(n_experts):
                        try:
                            bvals = [max(0.0, float(x)) for x in bl_kind[lk]]
                        except (TypeError, ValueError):
                            bvals = []
                        if bvals and all(math.isfinite(x) for x in bvals) and sum(bvals) > 1e-18:
                            mu_b = sum(bvals) / float(len(bvals))
                            out[kind][li] = [x / mu_b for x in bvals]
                            found = True
                            continue
                    if isinstance(bd_kind, dict) and isinstance(hits_src, dict):
                        dom_f: dict[str, list[float]] = {}
                        dom_h: dict[str, list[float]] = {}
                        for d, d_by_l in hits_src.items():
                            if isinstance(d_by_l, dict) and isinstance(d_by_l.get(lk), list) and len(d_by_l[lk]) == int(n_experts):
                                dom_h[str(d)] = d_by_l[lk]
                        for d, d_by_l in bd_kind.items():
                            if isinstance(d_by_l, dict) and isinstance(d_by_l.get(lk), list) and len(d_by_l[lk]) == int(n_experts):
                                dom_f[str(d)] = d_by_l[lk]
                        if dom_f and dom_h:
                            w_bl = compute_blended_expert_weights(
                                dom_f, dom_h, n_experts=int(n_experts), k0=k0_doc, fisher_beta=float(beta),
                            )
                            out[kind][li] = w_bl.tolist()
                            found = True
                            continue
                try:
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
    quality: str = "standard",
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
    personal_sensitivity_dir: Path | str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Build FITQ 2.0-dev ``fisher_1bwd`` sensitivity + ``plan_map`` stages (single-GPU or multi-GPU shard-merge)."""
    from fitq.budget.solver import build_automap_kwargs

    sens_dir = work_dir / "sensitivity"
    max_rows, n_probes = fisher_rows_probes(quality, fast_conversion=bool(opts.get("fast_conversion", False)))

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
        **({"personal_sensitivity_dir": str(personal_sensitivity_dir)} if personal_sensitivity_dir is not None else {}),
    }
    plan_map_cfg.pop("alloc", None)
    pm_stage = {
        "name": "plan_map",
        "module": "fitq.budget.automap",
        "argv": ["--json-config", json.dumps(plan_map_cfg, sort_keys=True)],
        "config": plan_map_cfg,
    }
    return [sens_stage, pm_stage], str(plan_map_out)


def build_looped_hybrid_sensitivity_stages(
    *,
    model_dir: Path,
    effective_text_dir: Path,
    work_dir: Path,
    effective_width_map: str | None,
    stage_device: str,
    gpus: list[str],
    quality: str = "standard",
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
    personal_sensitivity_dir: Path | str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Build FITQ 2.0-dev looped-architecture QBG-16 direct + 1-Bwd Fisher hybrid sensitivity + ``plan_map`` stages."""
    from fitq.budget.solver import build_automap_kwargs

    sens_dir = work_dir / "sensitivity"
    max_rows, n_probes = fisher_rows_probes(quality, fast_conversion=bool(opts.get("fast_conversion", False)))

    def _hybrid_cmd(out_p: Path, dev_s: str, extra: list[str] | None = None) -> list[str]:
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
            "--qbg-rows", "16",
            "--qbg-max-tokens", str(min(1024, int(eff_seq_len))),
            "--depth-rebalance-beta", f"{DEFAULT_LOOPED_HYBRID_DEPTH_BETA:g}",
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
        "module": "fitq.budget.looped_hybrid_sens",
        "argv": _hybrid_cmd(sens_dir, stage_device),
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
                "argv": _hybrid_cmd(sdir, "cuda:0", ["--shard", f"{idx_g}/{n_g}"]),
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
        **({"personal_sensitivity_dir": str(personal_sensitivity_dir)} if personal_sensitivity_dir is not None else {}),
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
    quality: str = "standard",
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
    personal_sensitivity_dir: Path | str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Build legacy 2pt-fp32 ``auto_sensitivity`` + ``plan_map`` stages (frozen FITQ 1.0 & opt-in legacy)."""
    from fitq.budget.solver import build_automap_kwargs

    sens_dir = work_dir / "sensitivity"

    def _sens_cmd(out_p: Path, dev_s: str, extra: list[str] | None = None) -> list[str]:
        cmd = [
            "--model", str(model_dir), "--text", str(effective_text_dir), "--out", str(out_p),
            "--device", dev_s, "--probe-pair", eff_probe_pair,
        ]
        if quality in ("standard", "balanced", "fast"):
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
        **({"personal_sensitivity_dir": str(personal_sensitivity_dir)} if personal_sensitivity_dir is not None else {}),
    }
    plan_map_cfg.pop("alloc", None)
    pm_stage = {
        "name": "plan_map", "module": "fitq.budget.automap",
        "argv": ["--json-config", json.dumps(plan_map_cfg, sort_keys=True)], "config": plan_map_cfg,
    }
    return [sens_stage, pm_stage], str(plan_map_out)
