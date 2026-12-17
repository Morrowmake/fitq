# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 2.0 allocation mode resolution, blended per-expert Fisher scoring, and personal-calibration helpers.

Modes (FITQ 2.0-dev only; frozen FITQ 1.0 behavior stays untouched):
  - ``lowest-error`` (default): floored-frequency x equal-domain per-hit Fisher scoring with up to
    3 distinct routed-expert codes per MoE layer.
  - ``fastest-serve``: uniform routed experts inside each MoE layer (``max_expert_codes=1``) while
    preserving full cross-layer and dense-trunk sensitivity allocation.
  - ``personal-calibration``: scores within-layer routed-expert importance via usage-weighted Fisher
    on user-supplied representative data (``--personal-data``) while restricting every MoE layer to
    adjacent ladder steps ``[base_step, base_step + 1]`` (``max_expert_codes=2``, safe floor).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from fitq.budget.fisher_sens import (
    DEFAULT_EB_K0,
    DEFAULT_EXPERT_BETA,
    DEFAULT_REF_SPEC,
    DEFAULT_WITHIN_LAYER_MODE,
    FisherSensitivityError,
    shrink_expert_fisher_eb,
)

VALID_ALLOC_MODES: tuple[str, ...] = ("lowest-error", "fastest-serve", "personal-calibration")
DEFAULT_ALLOC_MODE: str = "lowest-error"

# Verified blended per-expert Fisher defaults for lowest-error mode
BLENDED_FREQ_FLOOR: float = 0.75
BLENDED_FREQ_ALPHA: float = 0.25
BLENDED_FISHER_BETA: float = 0.5
BLENDED_EB_K0: float = DEFAULT_EB_K0


def resolve_alloc_mode(
    raw_mode: str | None,
    personal_data: str | Path | None,
    *,
    fitq_fmt: str = "2.0-dev",
    max_expert_codes_per_layer: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> dict[str, Any]:
    """Validate and resolve ``--mode``, ``--personal-data``, and ``--max-expert-codes`` without silent fallbacks."""
    m_raw = None if (raw_mode is None or str(raw_mode).strip() == "") else str(raw_mode).strip().lower()
    if m_raw is not None and m_raw not in VALID_ALLOC_MODES:
        raise error_cls(f"--mode must be one of {VALID_ALLOC_MODES}, got {raw_mode!r}")

    p_raw = None if (personal_data is None or str(personal_data).strip() == "") else str(personal_data).strip()

    if fitq_fmt == "1.0":
        if m_raw is not None:
            raise error_cls("--mode requires --format 2.0-dev (frozen FITQ 1.0 behavior is unchanged)")
        if p_raw is not None:
            raise error_cls("--personal-data requires --format 2.0-dev (frozen FITQ 1.0 behavior is unchanged)")
        return {
            "alloc_mode": None,
            "alloc_mode_explicit": False,
            "personal_data": None,
            "max_expert_codes_per_layer": max_expert_codes_per_layer,
            "expert_safe_floor": False,
            "expert_fisher_scoring": "usage_weighted",
        }

    if p_raw is not None and m_raw is None:
        eff_mode = "personal-calibration"
        mode_explicit = True
    elif m_raw is not None:
        eff_mode = m_raw
        mode_explicit = True
    else:
        eff_mode = DEFAULT_ALLOC_MODE
        mode_explicit = False

    if eff_mode == "personal-calibration" and p_raw is None:
        raise error_cls(
            "--mode personal-calibration requires --personal-data <path> "
            "(a file or directory of representative logs, sessions, or text)"
        )

    eff_mec = max_expert_codes_per_layer
    if eff_mec is not None and (isinstance(eff_mec, bool) or int(eff_mec) not in (0, 1, 2, 3)):
        raise error_cls(f"--max-expert-codes must be one of 0, 1, 2, 3, got {max_expert_codes_per_layer!r}")

    if eff_mode == "fastest-serve":
        if eff_mec is not None and int(eff_mec) != 1:
            raise error_cls(
                f"--mode fastest-serve enforces uniform experts per layer (--max-expert-codes 1) "
                f"and conflicts with --max-expert-codes {eff_mec}"
            )
        eff_mec = 1
        safe_floor = False
        scoring = "uniform"
    elif eff_mode == "personal-calibration":
        if eff_mec is not None and int(eff_mec) != 2:
            raise error_cls(
                f"--mode personal-calibration uses a safe 2-step floor (--max-expert-codes 2) "
                f"and conflicts with --max-expert-codes {eff_mec}"
            )
        eff_mec = 2
        safe_floor = True
        scoring = "usage_weighted"
    else:
        safe_floor = False
        scoring = "usage_weighted" if p_raw is not None else "blended"

    return {
        "alloc_mode": eff_mode,
        "alloc_mode_explicit": mode_explicit,
        "personal_data": p_raw,
        "max_expert_codes_per_layer": eff_mec,
        "expert_safe_floor": safe_floor,
        "expert_fisher_scoring": scoring,
    }


def resolve_automap_mode_state(
    alloc_mode: str | None,
    *,
    is_20: bool,
    is_moe: bool,
    max_expert_codes_per_layer: int | None,
    expert_safe_floor: bool,
    has_personal_data: bool = False,
    error_cls: type[Exception] = ValueError,
) -> tuple[str | None, int | None, bool, str]:
    """Resolve ``(eff_alloc_mode, eff_max_expert_codes, eff_safe_floor, scoring_mode)`` for ``automap.generate``."""
    if not is_20:
        if alloc_mode is not None:
            raise error_cls("--mode requires --format 2.0-dev (frozen FITQ 1.0 behavior is unchanged)")
        eff_mec = int(max_expert_codes_per_layer) if max_expert_codes_per_layer is not None else None
        return None, eff_mec, bool(expert_safe_floor), "usage_weighted"

    eff_mode = DEFAULT_ALLOC_MODE if alloc_mode is None else str(alloc_mode).strip().lower()
    if eff_mode not in VALID_ALLOC_MODES:
        raise error_cls(f"--mode must be one of {VALID_ALLOC_MODES}, got {alloc_mode!r}")

    if eff_mode == "fastest-serve":
        if max_expert_codes_per_layer is not None and int(max_expert_codes_per_layer) != 1:
            raise error_cls(
                f"--mode fastest-serve enforces uniform experts per layer (--max-expert-codes 1) "
                f"and conflicts with --max-expert-codes {max_expert_codes_per_layer}"
            )
        return eff_mode, (1 if is_moe else None), False, "uniform"

    if eff_mode == "personal-calibration":
        if max_expert_codes_per_layer is not None and int(max_expert_codes_per_layer) != 2:
            raise error_cls(
                f"--mode personal-calibration uses a safe 2-step floor (--max-expert-codes 2) "
                f"and conflicts with --max-expert-codes {max_expert_codes_per_layer}"
            )
        return eff_mode, (2 if is_moe else None), True, "usage_weighted"

    eff_mec = (
        int(max_expert_codes_per_layer)
        if max_expert_codes_per_layer is not None
        else (3 if is_moe else None)
    )
    scoring = "usage_weighted" if has_personal_data else "blended"
    return eff_mode, eff_mec, bool(expert_safe_floor), scoring


def blend_personal_sens_curves(
    base_curves: dict[str, dict[str, float]],
    pers_curves: dict[str, dict[str, float]] | None,
    *,
    weight: float = 0.5,
) -> dict[str, dict[str, float]]:
    """Scale-normalized blend of general and personal cross-layer unit sensitivity curves."""
    if not pers_curves:
        return base_curves
    w = max(0.0, min(1.0, float(weight)))
    common = [uid for uid in base_curves if uid in pers_curves]
    if not common:
        return base_curves
    base_tot = sum(sum(max(0.0, float(v)) for v in base_curves[uid].values()) for uid in common)
    pers_tot = sum(sum(max(0.0, float(v)) for v in pers_curves[uid].values()) for uid in common)
    if base_tot <= 1e-18 or pers_tot <= 1e-18:
        return base_curves
    scale = base_tot / pers_tot
    out: dict[str, dict[str, float]] = {}
    for uid, row in base_curves.items():
        p_row = pers_curves.get(uid)
        if not p_row:
            out[uid] = dict(row)
            continue
        out[uid] = {
            k: ((1.0 - w) * float(v) + w * float(p_row[k]) * scale) if k in p_row else float(v)
            for k, v in row.items()
        }
    return out


def compute_blended_expert_weights(
    fisher_by_domain: dict[str, np.ndarray | list[float]],
    hits_by_domain: dict[str, np.ndarray | list[int] | list[float]],
    *,
    n_experts: int,
    k0: float = BLENDED_EB_K0,
    freq_floor: float = BLENDED_FREQ_FLOOR,
    freq_alpha: float = BLENDED_FREQ_ALPHA,
    fisher_beta: float = BLENDED_FISHER_BETA,
) -> np.ndarray:
    """Compute floored-frequency x equal-domain per-hit Fisher per-expert importance weights (mean 1.0).

    Formula:
      1. For each active domain ``d`` (``sum(H_{d,e}) > 0``):
         - ``r_{d,e} = F_{d,e} / H_{d,e}`` on active experts (``H_{d,e} > 0``), ``0`` otherwise.
         - Inner Empirical-Bayes shrinkage with ``k_in = k0 / D`` toward the domain's active-expert mean:
           ``r_eb_{d,e} = (H_{d,e} * r_{d,e} + k_in * mean(r_{d, active})) / (H_{d,e} + k_in)``.
         - Normalize ``r_eb_d`` to mean ``1.0`` inside ``(domain, layer)``.
      2. Equal-domain mean across active domains: ``f_eq_e = mean_d(r_norm_{d,e})``.
      3. Outer Empirical-Bayes shrinkage with ``k0 = 64`` using total hits ``H_tot_e = sum_d H_{d,e}``:
         ``f_eb_e = (H_tot_e * f_eq_e + k0 * mean(f_eq[H_tot > 0])) / (H_tot_e + k0)``.
      4. Floored frequency factor:
         ``hits_norm_e = H_tot_e / mean(H_tot)``
         ``w_e = max(hits_norm_e, 0.75)^0.25 * (f_eb_e)^0.5``, normalized to mean ``1.0``.
    """
    n_e = int(n_experts)
    if n_e <= 0:
        raise FisherSensitivityError(f"n_experts must be > 0, got {n_experts!r}")

    active_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    tot_hits = np.zeros(n_e, dtype=np.float64)

    for dom in sorted(hits_by_domain.keys()):
        h_raw = hits_by_domain.get(dom)
        if h_raw is None:
            continue
        h_arr = np.maximum(0.0, np.asarray(h_raw, dtype=np.float64))
        if h_arr.shape != (n_e,) or not np.all(np.isfinite(h_arr)):
            raise FisherSensitivityError(f"invalid hits vector for domain {dom!r}: shape {h_arr.shape}")
        tot_hits += h_arr
        f_raw = fisher_by_domain.get(dom)
        if f_raw is None or float(h_arr.sum()) <= 0.0:
            continue
        f_arr = np.maximum(0.0, np.asarray(f_raw, dtype=np.float64))
        if f_arr.shape != (n_e,) or not np.all(np.isfinite(f_arr)):
            raise FisherSensitivityError(f"invalid fisher vector for domain {dom!r}: shape {f_arr.shape}")
        active_pairs.append((f_arr, h_arr))

    if not active_pairs:
        return np.ones(n_e, dtype=np.float64)

    k0_f = max(0.0, float(k0))
    k_in = k0_f / float(len(active_pairs))
    per_dom_norm: list[np.ndarray] = []

    for f_arr, h_arr in active_pairs:
        act = h_arr > 0.0
        r_e = np.where(act, f_arr / np.maximum(h_arr, 1e-12), 0.0)
        eb_d, _ = shrink_expert_fisher_eb(r_e, h_arr, k0=k_in)
        mu_d = float(eb_d.mean())
        if mu_d > 1e-18:
            per_dom_norm.append(eb_d / mu_d)

    if not per_dom_norm:
        return np.ones(n_e, dtype=np.float64)

    f_eq = np.mean(per_dom_norm, axis=0)
    f_eb, _ = shrink_expert_fisher_eb(f_eq, tot_hits, k0=k0_f)

    h_mean = float(tot_hits.mean())
    h_norm = (tot_hits / h_mean) if h_mean > 1e-12 else np.ones(n_e, dtype=np.float64)
    w_raw = (np.maximum(h_norm, float(freq_floor)) ** float(freq_alpha)) * (
        np.maximum(f_eb, 0.0) ** float(fisher_beta)
    )
    w_mean = float(w_raw.mean())
    if not math.isfinite(w_mean) or w_mean <= 1e-18:
        return np.ones(n_e, dtype=np.float64)
    return w_raw / w_mean


def _hash_file_into(h: "hashlib._Hash", fp: Path) -> None:
    with open(fp, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)


def hash_personal_data_source(
    path: str | Path,
    *,
    error_cls: type[Exception] = ValueError,
) -> tuple[str, bool]:
    """Validate ``--personal-data`` path and return ``(content_sha256, is_prebuilt_calib_dir)``.

    Supports prebuilt ``tokens.pt`` + ``manifest.json`` directories, standard ``.jsonl``/``.txt``
    files or directories, and native coding-agent session files/directories (Claude, Codex,
    Antigravity, Pi, OhMyPi, OpenCode).
    """
    from fitq.text import ingest as text_ingest
    from fitq.text import sessions as text_sessions

    p = Path(path).expanduser()
    if not p.exists():
        raise error_cls(f"--personal-data {path}: file or directory not found")

    h = hashlib.sha256()
    if text_ingest.is_prebuilt_calib_dir(p):
        h.update(b"prebuilt_calib_dir\0")
        for fname in ("manifest.json", "tokens.pt"):
            fp = p / fname
            h.update(fname.encode("utf-8") + b"\0")
            _hash_file_into(h, fp)
        return h.hexdigest(), True

    if text_sessions.is_native_session_path(p):
        native_files = text_sessions.iter_hashable_files_for_native_path(p)
        if not native_files:
            raise error_cls(f"--personal-data {p}: native session path contains no readable session files")
        h.update(b"native_sessions\0")
        base = p if p.is_dir() else p.parent
        for fp in native_files:
            try:
                rel = str(fp.relative_to(base))
            except ValueError:
                rel = fp.name
            h.update(rel.encode("utf-8") + b"\0")
            _hash_file_into(h, fp)
        return h.hexdigest(), False

    if p.is_file():
        if text_ingest._text_file_kind(p) is None:
            raise error_cls(
                f"--personal-data {p}: unsupported file extension {p.suffix!r} "
                "(expected .jsonl, .jsonl.gz, .txt, .txt.gz, or a native coding-agent session file)"
            )
        h.update(b"file\0" + p.name.encode("utf-8") + b"\0")
        _hash_file_into(h, p)
        return h.hexdigest(), False

    if p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.is_file() and text_ingest._text_file_kind(f) is not None)
        if not files:
            raise error_cls(
                f"--personal-data {p}: directory contains no .jsonl/.jsonl.gz, .txt/.txt.gz, "
                "native coding-agent session files, or prebuilt tokens.pt + manifest.json calibration directory"
            )
        h.update(b"dir\0")
        for fp in files:
            rel = str(fp.relative_to(p))
            h.update(rel.encode("utf-8") + b"\0")
            _hash_file_into(h, fp)
        return h.hexdigest(), False

    raise error_cls(f"--personal-data {path}: expected a file or directory")


validate_personal_data_path = hash_personal_data_source


def build_personal_calibration_stages(
    *,
    personal_data: str | Path,
    is_prebuilt: bool,
    model_dir: Path,
    work_dir: Path,
    stage_device: str,
    gpus: list[str],
    quality: str = "standard",
    opts: dict[str, Any],
    offload_argv: list[str],
    eff_seq_len: int,
    eff_calib_rows: int,
    pack_mode: str,
    no_stitch: bool,
    trust_remote_code: bool,
    seed_explicit: bool,
    seed_val: int,
    max_host_ram_bytes: int | None,
    fitq_fmt: str,
    ref_spec: str = DEFAULT_REF_SPEC,
    within_layer_mode: str = DEFAULT_WITHIN_LAYER_MODE,
    eb_k0: float = DEFAULT_EB_K0,
) -> tuple[list[dict[str, Any]], Path]:
    """Build ``ingest_personal`` (when raw text) + ``sensitivity_personal`` (1-GPU or multi-GPU shard-merge) stages."""
    import json
    from fitq.budget.fisher_stage import fisher_rows_probes

    stages: list[dict[str, Any]] = []
    if is_prebuilt:
        personal_text_dir = Path(personal_data)
    else:
        personal_text_dir = work_dir / "personal_calib"
        ingest_cfg = {
            "specs": [str(personal_data)],
            "model": str(model_dir),
            "out": str(personal_text_dir),
            "rows": int(eff_calib_rows),
            "extra_coverage_rows": 0,
            "seq_len": int(eff_seq_len),
            "domain_weights": None,
            "pack_mode": str(pack_mode),
            "no_stitch": bool(no_stitch),
            "pad_coverage_from_default": False,
            "trust_remote_code": bool(trust_remote_code),
        }
        stages.append({
            "name": "ingest_personal",
            "module": "fitq.text.ingest",
            "argv": ["--json-config", json.dumps(ingest_cfg, sort_keys=True)],
            "config": ingest_cfg,
        })

    pers_sens_dir = work_dir / "sensitivity_personal"
    max_rows, n_probes = fisher_rows_probes(quality)

    def _pfisher_cmd(out_p: Path, dev_s: str, extra: list[str] | None = None) -> list[str]:
        cmd = [
            "--model", str(model_dir),
            "--text", str(personal_text_dir),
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

    psens_stage: dict[str, Any] = {
        "name": "sensitivity_personal",
        "module": "fitq.budget.fisher_sens",
        "argv": _pfisher_cmd(pers_sens_dir, stage_device),
    }
    if len(gpus) > 1:
        n_g = len(gpus)
        shard_specs, shard_dirs = [], []
        for idx_g, gid in enumerate(gpus):
            sdir = pers_sens_dir / f"shard_{idx_g}"
            shard_dirs.append(str(sdir))
            shard_specs.append({
                "gpu": gid,
                "out": str(sdir),
                "shard": f"{idx_g}/{n_g}",
                "argv": _pfisher_cmd(sdir, "cuda:0", ["--shard", f"{idx_g}/{n_g}"]),
            })
        psens_stage["multi_gpu"] = {
            "mode": "shard_merge",
            "gpus": list(gpus),
            "shards": shard_specs,
            "merge_argv": ["--merge", *shard_dirs, "--out", str(pers_sens_dir)],
        }
    stages.append(psens_stage)
    return stages, pers_sens_dir


def build_all_sensitivity_stages(
    *,
    uses_fisher_sens: bool,
    uses_looped_hybrid: bool,
    uses_smart_moe: bool,
    runs_auto_sensitivity: bool,
    personal_data: str | Path | None,
    personal_is_prebuilt: bool,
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
    eff_calib_rows: int,
    eff_base_rows: int,
    pack_mode: str,
    no_stitch: bool,
    trust_remote_code: bool,
    eff_probe_pair: str,
    seed_explicit: bool,
    seed_val: int,
    max_host_ram_bytes: int | None,
    starts: int,
    sens_max_tokens_arg: str,
    stream_wave_size: str,
    clean_shard: str,
    per_expert_opt: bool | None,
    eff_allow_lowbit: bool,
    fitq_fmt: str,
) -> tuple[list[dict[str, Any]], str | None]:
    """Assemble general sensitivity + optional personal-calibration + ``plan_map`` stages."""
    import json
    from fitq.budget.fisher_stage import (
        build_fisher_sensitivity_stages,
        build_legacy_sensitivity_stages,
        build_looped_hybrid_sensitivity_stages,
    )
    from fitq.budget.preset_helpers import build_smart_moe_stages

    personal_stages: list[dict[str, Any]] = []
    pers_sens_dir: Path | None = None
    if personal_data is not None:
        personal_stages, pers_sens_dir = build_personal_calibration_stages(
            personal_data=personal_data, is_prebuilt=personal_is_prebuilt,
            model_dir=model_dir, work_dir=work_dir, stage_device=stage_device, gpus=gpus,
            quality=quality, opts=opts, offload_argv=offload_argv, eff_seq_len=eff_seq_len,
            eff_calib_rows=eff_calib_rows, pack_mode=pack_mode, no_stitch=no_stitch,
            trust_remote_code=trust_remote_code, seed_explicit=seed_explicit, seed_val=seed_val,
            max_host_ram_bytes=max_host_ram_bytes, fitq_fmt=fitq_fmt,
        )

    base_stages: list[dict[str, Any]] = []
    eff_wm = effective_width_map
    if uses_looped_hybrid:
        base_stages, eff_wm = build_looped_hybrid_sensitivity_stages(
            model_dir=model_dir, effective_text_dir=effective_text_dir, work_dir=work_dir,
            effective_width_map=eff_wm, stage_device=stage_device, gpus=gpus,
            quality=quality, opts=opts, offload_argv=offload_argv, eff_seq_len=eff_seq_len,
            seed_explicit=seed_explicit, seed_val=seed_val, max_host_ram_bytes=max_host_ram_bytes,
            per_expert_opt=per_expert_opt, eff_allow_lowbit=eff_allow_lowbit, fitq_fmt=fitq_fmt,
            personal_sensitivity_dir=pers_sens_dir,
        )
    elif uses_fisher_sens:
        base_stages, eff_wm = build_fisher_sensitivity_stages(
            model_dir=model_dir, effective_text_dir=effective_text_dir, work_dir=work_dir,
            effective_width_map=eff_wm, stage_device=stage_device, gpus=gpus,
            quality=quality, opts=opts, offload_argv=offload_argv, eff_seq_len=eff_seq_len,
            seed_explicit=seed_explicit, seed_val=seed_val, max_host_ram_bytes=max_host_ram_bytes,
            per_expert_opt=per_expert_opt, eff_allow_lowbit=eff_allow_lowbit, fitq_fmt=fitq_fmt,
            personal_sensitivity_dir=pers_sens_dir,
        )
    elif uses_smart_moe:
        base_stages, eff_wm = build_smart_moe_stages(
            model_dir=model_dir, effective_text_dir=effective_text_dir, work_dir=work_dir,
            effective_width_map=eff_wm, stage_device=stage_device, gpus=gpus, opts=opts,
            offload_argv=offload_argv, eff_base_rows=eff_base_rows, eff_seq_len=eff_seq_len,
            per_expert_opt=per_expert_opt, eff_allow_lowbit=eff_allow_lowbit, fitq_fmt=fitq_fmt,
        )
        if pers_sens_dir is not None and base_stages and base_stages[-1].get("name") == "plan_map":
            base_stages[-1]["config"]["personal_sensitivity_dir"] = str(pers_sens_dir)
            base_stages[-1]["argv"] = ["--json-config", json.dumps(base_stages[-1]["config"], sort_keys=True)]
    elif runs_auto_sensitivity:
        base_stages, eff_wm = build_legacy_sensitivity_stages(
            model_dir=model_dir, effective_text_dir=effective_text_dir, work_dir=work_dir,
            effective_width_map=eff_wm, stage_device=stage_device, gpus=gpus,
            quality=quality, opts=opts, offload_argv=offload_argv, eff_probe_pair=eff_probe_pair,
            seed_explicit=seed_explicit, seed_val=seed_val, fitq_fmt=fitq_fmt, starts=starts,
            sens_max_tokens_arg=sens_max_tokens_arg, stream_wave_size=stream_wave_size,
            max_host_ram_bytes=max_host_ram_bytes, clean_shard=clean_shard,
            per_expert_opt=per_expert_opt, eff_allow_lowbit=eff_allow_lowbit,
            personal_sensitivity_dir=pers_sens_dir,
        )

    if not personal_stages or pers_sens_dir is None:
        return base_stages, eff_wm
    if base_stages and base_stages[-1].get("name") == "plan_map":
        return [*base_stages[:-1], *personal_stages, base_stages[-1]], eff_wm

    plan_map_out = Path(eff_wm) if eff_wm else (work_dir / "auto_width_map.json")
    has_sens = opts.get("sensitivity") is not None
    pm_opts = dict(opts)
    if not any(pm_opts.get(k) is not None for k in ("vram_gib", "target_gb", "bpw", "bits")) and not pm_opts.get("role_widths"):
        pm_opts["bpw"] = 4.0
    pm_cfg = {
        **pm_opts,
        "model": str(model_dir),
        "out_map": str(plan_map_out),
        "out_result": str(work_dir / "plan_map_result.json"),
        "sensitivity_dir": str(opts["sensitivity"]) if has_sens else str(pers_sens_dir),
        "personal_sensitivity_dir": str(pers_sens_dir),
        "per_expert": per_expert_opt,
        "allow_lowbit": bool(eff_allow_lowbit),
        "fitq_format": fitq_fmt,
    }
    if not has_sens:
        pm_cfg["smart_moe"] = True
    pm_cfg.pop("alloc", None)
    pm_stage = {
        "name": "plan_map",
        "module": "fitq.budget.automap",
        "argv": ["--json-config", json.dumps(pm_cfg, sort_keys=True)],
        "config": pm_cfg,
    }
    return [*base_stages, *personal_stages, pm_stage], str(plan_map_out)
