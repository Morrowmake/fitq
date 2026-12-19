# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""High-level FITQ quantization orchestrator (``fitq quantize``).

Runs the unified FITQ pipeline end-to-end with clean hardware-neutral targeting and
optional multi-GPU orchestration (``--gpus 0,1,...`` / ``--gpus auto``):
  1. ``ingest``      — tokenize & pack plain ``.jsonl`` / ``.txt`` / dir / ``cat=file.jsonl`` / HF dataset (skipped if ``--text`` is already packed)
  2. ``sensitivity`` — fast 32-row stratified multi-domain KL + auto-scaled clean MoE routing pass (default ``--quality max`` without precomputed ``--sensitivity``; sharded across ``--gpus``)
  3. ``plan_map``    — unified DP + per-expert MoE width-map synthesis (when ``sensitivity`` runs)
  4. ``hout``        — compute output-side Fisher statistics in a clean subprocess with ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` (``--experts off``; sharded via ``--row-range`` across ``--gpus``)
  5. ``convert``     — quantize the checkpoint into a FITQ model folder (``model.fitq`` + tokenizer/configs; MoE lead+workers across ``--gpus``)
  6. ``verify``      — verify header, payload SHA-256s, ``model.fitq.sha256``, FITQ codes, finite non-zero scales, TP compatibility, and folder files; cleans up ``work_dir`` ONLY after verified PASS

Sizing modes (give at most one):
  - ``--vram SIZE [--cards N] [--context TOK] [--users U] [--kv-dtype bf16|q8] [--reserve SIZE] [--drafter ...]``
  - ``--target-gb G`` (on-disk GB cap)
  - ``--bpw B`` (average trunk bits/weight)
  - ``--bits {2,2.5,3,3.5,4,5,6}`` (uniform FITQ trellis width)
  - ``--width-map FILE`` (explicit ``qf-widthmap/1`` map)
"""
from __future__ import annotations

import argparse
from enum import Enum
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from fitq.budget import automap, rules
from fitq.budget.fisher_stage import (
    is_looped_architecture as _is_looped_architecture,
    resolve_sensitivity_method as _resolve_sensitivity_method,
)
from fitq.budget.modes import (
    build_all_sensitivity_stages as _build_all_sensitivity_stages,
    hash_personal_data_source as _hash_personal_data_source,
)
from fitq.budget.preset_helpers import (
    is_all_model_roles_pinned as _is_all_model_roles_pinned,
    run_verify_lowbit_for_plan_map as _run_verify_lowbit_for_plan_map,
    should_use_smart_moe as _should_use_smart_moe,
)
from fitq.budget.probe_math import select_probe_pair_for_budget
from fitq.budget.memory import (
    estimate_hout_segment as _estimate_hout_segment,
    hout_scratch_per_row_bytes as _hout_scratch_per_row_bytes,
    linear_attention_dependency_warning as _linear_attention_dependency_warning,
    select_hout_row_chunk as _select_hout_row_chunk,
)
from fitq.budget.solver import (
    build_automap_kwargs,
    enforce_lowbit_gate,
    enforce_prefer_speed_moe,
    validate_targeting_opts,
)
from fitq.cli_ux import (
    DEFAULT_FORMAT,
    LOWBIT_WARN_BPW_20,
    confirm_long_run,
    estimate_convert_eta_seconds,
    format_convert_preflight_card,
    normalize_format_arg,
)
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.runtime.preflight import (
    check_cuda_preflight as _check_cuda_preflight,
    check_out_overwrite_preflight as _check_out_overwrite_preflight,
    collect_toolchain_metadata as _collect_toolchain_metadata,
)
from fitq.probe import detect_best_device, probe_hardware
from fitq.convert.runtime.subprocess_orch import (
    MergeMode,
    compute_row_ranges,
    detect_visible_gpus as _detect_visible_gpus,
    free_disk_bytes as _free_disk_bytes,
    gpu_env as _gpu_env,
    has_valid_hout_manifest as _has_valid_hout_manifest,
    is_safe_work_dir as _is_safe_work_dir_to_delete,
    parse_gpus as _orch_parse_gpus,
    query_nvidia_smi_gpus as _query_nvidia_smi_gpus,
    run_parallel_shard_merge as _orch_run_parallel_shard_merge,
    run_stage as _run_stage_subprocess,
    spawn_stage as _spawn_stage_subprocess,
    subprocess_env as _subprocess_env,
    terminate_procs as _terminate_procs,
    visible_devices_var as _visible_devices_var,
)
from fitq.format.codes import ASYM_MAX_EFFORT, LOWBIT_GATE_WEIGHTS, default_code, effort_ok, parse_bits
from fitq.plan import PlanError, add_targeting_arguments, parse_targeting_options, resolve_model_dir
from fitq.text import ingest as text_ingest
from fitq.text.schema import peek_calib_meta as _peek_prebuilt_calib_meta

DEFAULT_CALIB_TEXT = text_ingest.FALLBACK_HF_CALIB
DEFAULT_DENSE_CALIB_ROWS = 128
DEFAULT_DENSE_MAX_CALIB_ROWS = 256
DEFAULT_MOE_BASE_CALIB_ROWS = 128
DEFAULT_FITQ2_BASE_CALIB_ROWS = 256
MAX_AUTO_MOE_COVERAGE_ROWS = 2048


DEFAULT_PACK_MODE = "single-doc"


def _resolve_default_calib() -> tuple[str, bool]:
    """Return ``(spec, is_bundled)`` for default calibration text."""
    return text_ingest.default_calib_source()


def _auto_moe_coverage_rows(model_dir: Path, seq_len: int, base_rows: int) -> int:
    """Auto-size extra MoE coverage pool rows from the model's ``(E, top_k, d_in)`` in ``config.json``."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return base_rows
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return base_rows
    cfgs = [raw]
    for sub in ("text_config", "llm_config", "language_config"):
        if isinstance(raw.get(sub), dict):
            cfgs.insert(0, raw[sub])

    def _pick(keys: tuple[str, ...]) -> int | None:
        for c in cfgs:
            for k in keys:
                v = c.get(k)
                if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                    return int(v)
        return None

    n_exp = _pick(("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"))
    if n_exp is None or n_exp <= 1:
        return base_rows
    top_k = _pick(("num_experts_per_tok", "num_selected_experts", "top_k", "router_top_k")) or 2
    d_in = _pick(("hidden_size", "d_model", "n_embd")) or 2048
    cover_n = 2 * d_in
    # 4x skew factor over uniform routing so cold-tail experts reach N >= 2 * d_in; per-layer capture stops early once full
    need = int(math.ceil(4.0 * float(n_exp) * float(cover_n) / float(max(1, top_k * int(seq_len)))))
    return min(MAX_AUTO_MOE_COVERAGE_ROWS, max(int(base_rows), need))

PIPELINE_STATE_FORMAT = "fitq-pipeline-state/1"

_VISION_TO_DRIVER = {"omit": "omit", "int8": "int8row", "exact": "exact"}
_MTP_TO_DRIVER = {"omit": "omit", "keep": "packed4"}
_PKG_ROOT = Path(__file__).resolve().parents[1]


class StageState(str, Enum):
    """Explicit execution state of a ``fitq quantize`` pipeline stage."""
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    DONE = "done"
    FAILED = "failed"


class QuantizeError(ValueError):
    """Hard refusal for invalid ``fitq quantize`` inputs or configuration."""


def parse_gpus(spec: str | None) -> list[str]:
    """Parse ``--gpus`` spec (``0,1,2,3`` or ``auto``) into a deduplicated list of physical/visible GPU IDs."""
    return _orch_parse_gpus(spec, error_cls=QuantizeError)


_CONVERT_SIGNATURE_STRIP_FLAGS = frozenset({"--low-disk", "--keep-work", "--defer-work-cleanup"})


def _strip_argv_flags(
    argv: list[str],
    val_flags: tuple[str, ...] = (),
    bool_flags: frozenset[str] | tuple[str, ...] = (),
) -> list[str]:
    norm: list[str] = []
    i = 0
    while i < len(argv):
        tok = str(argv[i])
        if tok in val_flags:
            i += 2
            continue
        if tok in bool_flags:
            i += 1
            continue
        norm.append(tok)
        i += 1
    return norm


def _normalize_stage_for_signature(stage: dict) -> dict:
    """Strip ephemeral execution knobs (--row-chunk, --mem-divisor, hout --segment, --offload-experts*, --expert-source, --stream-wave-size, --clean-shard, --pipeline, disk/cleanup flags) from plan_signature."""
    ephemeral_offload = ("--offload-experts", "--offload-expert-chunk", "--expert-source")
    ephemeral_sens = (*ephemeral_offload, "--stream-wave-size", "--clean-shard")
    name = stage.get("name")
    if name == "hout":
        return {
            "name": "hout",
            "module": stage.get("module"),
            "argv": _strip_argv_flags(list(stage.get("argv") or ()), ("--row-chunk", "--mem-divisor", "--segment", "--chunk-dir", "--grad-dir", *ephemeral_offload)),
        }
    val_strip = (
        (*ephemeral_offload, "--pipeline")
        if name == "convert"
        else (ephemeral_sens if name == "sensitivity" else ephemeral_offload)
    )
    bool_strip = _CONVERT_SIGNATURE_STRIP_FLAGS if name == "convert" else ()
    out = {
        "name": name,
        "module": stage.get("module"),
        "argv": _strip_argv_flags(list(stage.get("argv") or ()), val_strip, bool_strip),
    }
    if "multi_gpu" in stage:
        mg = dict(stage["multi_gpu"])
        mg.pop("clean_shard", None)
        if isinstance(mg.get("lead"), dict) and "argv" in mg["lead"]:
            mg["lead"] = {**mg["lead"], "argv": _strip_argv_flags(list(mg["lead"]["argv"]), val_strip, bool_strip)}
        if isinstance(mg.get("workers"), list):
            mg["workers"] = [
                {**w, "argv": _strip_argv_flags(list(w["argv"]), val_strip, bool_strip)}
                if isinstance(w, dict) and "argv" in w else w
                for w in mg["workers"]
            ]
        if isinstance(mg.get("clean_argv"), list):
            mg["clean_argv"] = _strip_argv_flags(list(mg["clean_argv"]), val_strip, bool_strip)
        if isinstance(mg.get("shards"), list):
            mg["shards"] = [
                {**sh, "argv": _strip_argv_flags(list(sh["argv"]), val_strip, bool_strip)}
                if isinstance(sh, dict) and "argv" in sh else sh
                for sh in mg["shards"]
            ]
        out["multi_gpu"] = mg
    return out


def plan_signature(plan: dict) -> str:
    """Deterministic SHA-256 signature of a normalized ``fitq quantize`` plan for safe resume."""
    payload = {
        "model": str(Path(plan["model"]).resolve()),
        "model_settings": plan.get("model_settings"),
        "quality": plan.get("quality"),
        **({"fast_conversion": True} if plan.get("fast_conversion") else {}),
        **({"sensitivity_method": plan.get("sensitivity_method")} if plan.get("sensitivity_method") not in (None, "legacy") else {}),
        "prefer_speed": plan.get("prefer_speed"),
        **({"max_codes": plan.get("max_codes")} if plan.get("max_codes") is not None else {}),
        **({"max_expert_codes_per_layer": plan.get("max_expert_codes_per_layer")} if plan.get("max_expert_codes_per_layer") is not None else {}),
        **({"expert_safe_floor": True} if plan.get("expert_safe_floor") else {}),
        **({"personal_layer_weight": float(plan["personal_layer_weight"])} if plan.get("personal_layer_weight") is not None else {}),
        **({"personalize_sha256": plan.get("personalize_sha256")} if plan.get("personalize_sha256") else {}),
        **({"calib_sources_sha256": plan.get("calib_sources_sha256")} if plan.get("calib_sources_sha256") else {}),
        "vision": plan.get("vision"),
        "mtp": plan.get("mtp"),
        **({"mtp_code": plan.get("mtp_code")} if plan.get("mtp_code") is not None else {}),
        **({"head": plan.get("head")} if plan.get("head") is not None else {}),
        **({"seed": int(plan["seed"])} if plan.get("seed", 0) != 0 else {}),
        **({"embedding": plan.get("embedding")} if plan.get("embedding", "int8row") != "int8row" else {}),
        **({"table": plan.get("table")} if plan.get("table", rules.TABLE_DEFAULT) != rules.TABLE_DEFAULT else {}),
        **({"role_widths": plan.get("role_widths")} if plan.get("role_widths") else {}),
        "tp_safe": plan.get("tp_safe"),
        "gpus": plan.get("gpus") or [],
        "sizing": plan.get("sizing"),
        "fitq_format": plan.get("fitq_format"),
        **({"starts": plan.get("starts")} if plan.get("starts", 1) != 1 else {}),
        "out": str(Path(plan["out"]).resolve()),
        "stages": [_normalize_stage_for_signature(s) for s in plan.get("stages", [])],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _write_pipeline_state(path: Path, state: dict) -> None:
    atomic_write_json(path, state, indent=2, sort_keys=True, trailing_newline=True)


def _init_or_resume_state(plan: dict) -> tuple[Path, dict]:
    """Load and verify existing ``pipeline_state.json`` for resume, or initialize a new one atomically."""
    state_path = Path(plan["work"]) / "pipeline_state.json"
    sig = plan_signature(plan)
    if state_path.is_file():
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise QuantizeError(f"cannot read {state_path}: {e}") from None
        if not isinstance(prev, dict) or prev.get("format") != PIPELINE_STATE_FORMAT:
            raise QuantizeError(f"{state_path}: invalid pipeline state format (expected {PIPELINE_STATE_FORMAT!r})")
        if prev.get("signature") != sig:
            raise QuantizeError(
                f"cannot resume from {state_path}: config signature mismatch "
                f"(existing {str(prev.get('signature'))[:12]} != current {sig[:12]}); "
                f"use a fresh --work directory or match the original options"
            )
        return state_path, prev
    state = {
        "format": PIPELINE_STATE_FORMAT,
        "signature": sig,
        "toolchain": plan.get("toolchain") or _collect_toolchain_metadata(),
        "stages": {s["name"]: {"state": StageState.PENDING.value, "rc": None} for s in plan["stages"]},
    }
    _write_pipeline_state(state_path, state)
    return state_path, state


def _validate_text_inputs(text_specs: list[str] | None, domain_weights: str | None) -> tuple[list[tuple[str | None, str]], bool, bool, bool]:
    """Validate ``--text`` specs and return ``(parsed_specs, is_prebuilt_dir, used_default, used_bundled_default)``."""
    used_default = not text_specs
    used_bundled = False
    if used_default:
        try:
            def_spec, used_bundled = _resolve_default_calib()
        except text_ingest.IngestError as e:
            raise QuantizeError(str(e)) from None
        eff_specs = [def_spec]
    else:
        eff_specs = text_specs
    try:
        parsed = text_ingest.parse_text_specs(eff_specs)
        if domain_weights is not None:
            text_ingest.parse_domain_weights(domain_weights)
    except text_ingest.IngestError as e:
        raise QuantizeError(str(e)) from None

    if len(parsed) == 1 and parsed[0][0] is None and text_ingest.is_prebuilt_calib_dir(parsed[0][1]):
        return parsed, True, False, False

    if not used_bundled and len(parsed) == 1 and parsed[0][0] is None:
        try:
            if (
                text_ingest.DEFAULT_CALIB_PATH.is_file()
                and Path(parsed[0][1]).resolve() == text_ingest.DEFAULT_CALIB_PATH.resolve()
            ):
                used_bundled = True
        except OSError:
            pass

    # Validate local paths exist (never mistake missing local .jsonl/.txt paths for HuggingFace datasets!)
    for _cat, src in parsed:
        p = Path(src)
        if not p.exists() and not text_ingest.is_hf_dataset_spec(src):
            raise QuantizeError(f"--calib {src}: file or directory not found")
    return parsed, False, used_default, used_bundled


def _peek_prebuilt_calib_rows(text_dir: Path) -> tuple[int | None, int | None]:
    """Return ``(rows, base_rows)`` from a prebuilt calibration directory's ``manifest.json`` (or ``tokens.pt``)."""
    rows, base_rows, _ = _peek_prebuilt_calib_meta(text_dir)
    return rows, base_rows


def _preflight_checks(plan: dict, a: argparse.Namespace) -> None:
    """Fast upfront checks before multi-hour sensitivity/H_out stages (zero CUDA init in parent)."""
    from fitq.format import header as hx_header

    model_dir = Path(plan["model"])
    try:
        hx_header.source_files_meta(model_dir)
    except hx_header.HxFormatError as e:
        raise QuantizeError(f"preflight failed: {e}") from None

    try:
        _check_out_overwrite_preflight(plan, plan_signature_fn=plan_signature)
    except RuntimeError as e:
        raise QuantizeError(f"preflight failed: {e}") from None

    stage_dev = str(plan.get("device") or getattr(a, "device", "auto") or "auto").strip().lower()
    if stage_dev == "auto":
        stage_dev = detect_best_device()
    needs_cuda = (bool(plan.get("gpus")) or stage_dev.startswith("cuda")) and any(
        s["name"] in ("convert", "hout", "sensitivity") for s in (plan.get("stages") or [])
    )
    if not needs_cuda or stage_dev == "cpu" or stage_dev.startswith("mps"):
        return

    gpus = [str(g) for g in (plan.get("gpus") or [])]
    if not gpus:
        cvd = os.environ.get(_visible_devices_var())
        if cvd is not None:
            gpus = [t.strip() for t in cvd.split(",") if t.strip()]
    smi = _query_nvidia_smi_gpus()
    selected_arch: tuple[int, int] | None = None
    if smi:
        selected = [g for g in gpus if g in smi] if gpus else sorted(smi.keys(), key=lambda x: int(x) if x.isdigit() else 0)
        for gid in selected:
            _, (maj, minr) = smi[gid]
            if maj < 8:
                raise QuantizeError(
                    f"preflight failed: GPU {gid} has compute capability sm_{maj}{minr}; "
                    f"FITQ CUDA trellis encoders require NVIDIA Ampere or newer (sm_80+)"
                )
        if selected:
            selected_arch = smi[selected[0]][1]

    try:
        plan["toolchain"] = _check_cuda_preflight(plan=plan, selected_arch=selected_arch)
    except RuntimeError as e:
        raise QuantizeError(f"preflight failed: {e}") from None


def _hout_cmd(
    model_dir: Path, text_dir: Path, out_dir: Path, device: str, threads: int,
    hout_row_chunk: str, hout_rows: int | None, model_settings: str | None,
    offload_argv: list[str] | None = None, extra: list[str] | None = None,
    width_map: str | None = None, segment: str | None = None,
) -> list[str]:
    argv = [
        "--model", str(model_dir), "--text", str(text_dir), "--out", str(out_dir),
        "--device", device, "--threads", str(threads),
        "--experts", "off", "--sums", "split", "--row-chunk", hout_row_chunk,
        "--segment", str(segment) if segment is not None else "auto", "--max-minutes", "0",
    ]
    if extra:
        argv += extra
    if hout_rows is not None:
        argv += ["--rows", str(hout_rows)]
    if model_settings:
        argv += ["--model-settings", model_settings]
    if width_map:
        argv += ["--width-map", str(width_map)]
    if offload_argv:
        argv += list(offload_argv)
    return argv


def _build_hout_waves_plan(
    *, work_dir: Path, hout_dir: Path, model_dir: Path, effective_text_dir: Path,
    gpus: list[str], stage_device: str, threads: int, hout_row_chunk: str,
    hout_rows: int | None, n_est_rows: int, n_apps: int, seq_len: int, hidden_size: int,
    hc_mult: int, is_looped: bool, model_settings: str | None, has_history: bool = False,
    carry_mult: int | None = None, segment: int = 1, free_bytes_override: int | None = None,
    defer_disk_error: bool = False, offload_argv: list[str] | None = None,
    width_map: str | None = None, segment_arg: str | None = None, keep_work: bool = False, per_layer_hout_bytes: int | None = None,
) -> dict | None:
    """Build disk-bounded sequential multi-wave ``hout`` plan when ``--row-chunk off`` exceeds free disk or N GPUs > 1."""
    n_rows_i = max(1, int(n_est_rows))
    n_waves, wave_spans, deferred_err = 1, [(0, n_rows_i)], None

    if hout_row_chunk == "off":
        per_row_b = _hout_scratch_per_row_bytes(
            n_apps=n_apps, seq_len=seq_len, hidden_size=hidden_size, hc_mult=hc_mult,
            is_looped=is_looped, has_history=has_history, carry_mult=carry_mult, segment=segment,
        )
        free_b = _free_disk_bytes(work_dir) if free_bytes_override is None else int(free_bytes_override)
        if free_b is not None:
            if per_row_b > int(0.85 * free_b):
                msg = (
                    f"insufficient scratch disk for hout (--row-chunk off): even 1 row needs "
                    f"~{per_row_b / 1e9:.2f} GB, free disk at {work_dir} is {free_b / 1e9:.2f} GB"
                )
                if defer_disk_error:
                    deferred_err = msg
                else:
                    raise QuantizeError(msg)
            elif per_row_b * n_rows_i > int(0.55 * free_b):
                max_wave_rows = max(1, int(0.50 * free_b) // per_row_b)
                n_waves = max(1, int(math.ceil(n_rows_i / float(max_wave_rows))))
                wave_spans = compute_row_ranges(n_rows_i, n_waves)

    if deferred_err is not None:
        return {"mode": "deferred_disk_error", "error": deferred_err}
    if n_waves == 1 and len(gpus) <= 1:
        return None

    n_parallel = max(1, len(gpus))
    waves, flat_shards, shard_dirs, used_gpus_set, global_idx = [], [], [], [], 0
    for w_idx, (wr0, wr1) in enumerate(wave_spans):
        w_count = wr1 - wr0
        sub_spans = compute_row_ranges(w_count, min(n_parallel, w_count))
        wave_shards: list[dict] = []
        for idx_g, (sr0, sr1) in enumerate(sub_spans):
            r0, r1 = wr0 + sr0, wr0 + sr1
            gid = gpus[idx_g] if gpus else None
            if gid is not None and gid not in used_gpus_set:
                used_gpus_set.append(gid)
            sdir = work_dir / f"hout_shard_{global_idx}"
            global_idx += 1
            shard_dirs.append(str(sdir))
            extra = ["--row-range", f"{r0}:{r1}"] + (["--mem-divisor", str(len(sub_spans))] if len(sub_spans) > 1 else [])
            sh_spec = {
                "gpu": gid, "row_range": f"{r0}:{r1}", "out": str(sdir), "wave": w_idx,
                "argv": _hout_cmd(model_dir, effective_text_dir, sdir, "cuda:0" if gid is not None else stage_device,
                                  threads, hout_row_chunk, hout_rows, model_settings, offload_argv, extra,
                                  width_map=width_map, segment=segment_arg),
            }
            wave_shards.append(sh_spec)
            flat_shards.append(sh_spec)
        waves.append(wave_shards)

    merge_argv = ["--model", str(model_dir), "--text", str(effective_text_dir), "--out", str(hout_dir), "--threads", str(threads)]
    if hout_rows is not None:
        merge_argv += ["--rows", str(hout_rows)]
    if model_settings:
        merge_argv += ["--model-settings", model_settings]
    merge_argv += ["--merge", *shard_dirs] + ([] if keep_work else ["--prune-shards"])

    from fitq.convert.hout_reduce import build_shared_reduce_spec
    sr_spec = build_shared_reduce_spec(
        work_dir=work_dir, hout_dir=hout_dir, model_dir=model_dir, effective_text_dir=effective_text_dir,
        threads=threads, hout_rows=hout_rows, model_settings=model_settings, n_ranks=len(waves[0]),
        per_layer_bytes=per_layer_hout_bytes, keep_work=keep_work,
    ) if (not is_looped and len(waves) == 1 and len(waves[0]) > 1) else None
    return {
        "mode": "row_range_merge", "gpus": used_gpus_set, "n_waves": len(waves), "waves": waves,
        "shards": flat_shards, "merge_argv": merge_argv, **({"shared_reduce": sr_spec} if sr_spec else {}),
        "wave_plan_params": {
            "work_dir": str(work_dir), "hout_dir": str(hout_dir), "model_dir": str(model_dir),
            "effective_text_dir": str(effective_text_dir), "all_gpus": list(gpus), "stage_device": stage_device,
            "threads": int(threads), "hout_row_chunk": hout_row_chunk, "n_apps": int(n_apps),
            "seq_len": int(seq_len), "hidden_size": int(hidden_size), "hc_mult": int(hc_mult),
            "has_history": bool(has_history), "carry_mult": carry_mult, "segment": int(max(1, segment)),
            "is_looped": bool(is_looped), "model_settings": model_settings, "offload_argv": list(offload_argv or ()),
            "width_map": width_map, "segment_arg": segment_arg, "keep_work": bool(keep_work), "per_layer_hout_bytes": per_layer_hout_bytes,
        },
    }


def _compute_moe_tap_chunk(
    n_experts: int,
    n_gpus: int,
    *,
    hidden_size: int = 0,
    moe_intermediate_size: int = 0,
    total_vram_bytes: int | None = None,
) -> int:
    """R8: Optimal multi-GPU MoE ``--tap-chunk`` (aligned to 16, VRAM-capped along 64 -> 32 -> 16 -> 8)."""
    from fitq.convert.families._common import auto_cap_moe_tap_chunk

    base = max(16, min(64, ((int(n_experts) // max(1, 2 * int(n_gpus))) // 16) * 16))
    if hidden_size > 0 and moe_intermediate_size > 0 and total_vram_bytes is not None:
        return auto_cap_moe_tap_chunk(base, hidden_size, moe_intermediate_size, total_vram_bytes)
    return base


def _compute_moe_pipeline_depth(
    n_gpus: int,
    work_dir: Path,
    *,
    n_rows: int,
    seq_len: int,
    hidden_size: int,
    free_bytes_override: int | None = None,
) -> int:
    """Multi-GPU MoE ``--pipeline`` depth: ``max(3, n_gpus)`` when scratch disk permits, else bounded cleanly >= 2."""
    target = max(3, int(n_gpus))
    free_b = _free_disk_bytes(work_dir) if free_bytes_override is None else int(free_bytes_override)
    if free_b is None:
        return target
    per_layer_b = max(1, int(max(1, n_rows)) * int(max(1, seq_len)) * (int(max(1, hidden_size)) * 2 + 64))
    max_by_disk = max(2, int(0.35 * free_b) // per_layer_b)
    return max(2, min(target, max_by_disk))


def _model_max_position_embeddings(model_dir: Path) -> int | None:
    """Return positive ``max_position_embeddings`` from ``config.json`` (text_config first), else None."""
    cfg_p = Path(model_dir) / "config.json"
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


def _compute_calib_bs(seq_len: int) -> int:
    """R9: Token-budget-safe ``--calib-bs`` so ``--seq-len > 4096`` never crashes driver.py."""
    return min(8, max(1, 32768 // max(1, int(seq_len))))


def _parse_int_opt(flag: str, raw, *, lo: int, default: int | None = None, allow_auto: bool = False) -> int | None:
    if raw is None:
        return default
    if allow_auto and isinstance(raw, str) and raw.strip().lower() == "auto":
        return None
    if isinstance(raw, bool):
        raise QuantizeError(f"{flag} must be {'auto or ' if allow_auto else ''}an integer >= {lo}, got {raw!r}")
    try:
        v = int(raw)
    except (TypeError, ValueError):
        raise QuantizeError(f"{flag} must be {'auto or ' if allow_auto else ''}an integer >= {lo}, got {raw!r}") from None
    if v < lo:
        raise QuantizeError(f"{flag} must be >= {lo}, got {v}")
    return v


def _validate_end_opt(opt: str, val: str, fitq_fmt: str, named: tuple[str, ...]) -> str:
    v = str(val).strip()
    if v in named:
        return v
    code, _, eff = v.partition(":")
    from fitq.format.codes import code_info, effort_ok, efforts_of
    try:
        code_info(code, snapshot=fitq_fmt)
    except ValueError as e:
        raise QuantizeError(f"--{opt} {val!r}: {e} (expected one of {list(named)} or CODE[:EFFORT])") from None
    if eff and not effort_ok(code, eff, snapshot=fitq_fmt):
        raise QuantizeError(f"--{opt} {val!r}: effort {eff!r} not valid for {code} ({efforts_of(code, snapshot=fitq_fmt)})")
    return v


def _build_plan_with_automap(a: argparse.Namespace) -> tuple[dict, dict | None]:
    """Validate inputs and construct the deterministic multi-stage plan plus optional auto width-map doc."""
    try:
        model_dir = resolve_model_dir(a.model)
    except PlanError as e:
        raise QuantizeError(str(e)) from None
    cfg_path = model_dir / "config.json"
    if not model_dir.is_dir() or not cfg_path.is_file():
        raise QuantizeError(f"--model {model_dir}: directory with config.json not found")
    if a.width_map is not None and not Path(a.width_map).is_file():
        raise QuantizeError(f"--width-map {a.width_map}: file not found")
    if a.hout is not None and not Path(a.hout).is_dir():
        raise QuantizeError(f"--hout {a.hout}: directory not found")

    raw_device = str(getattr(a, "device", "auto") or "auto").strip().lower()
    raw_gpus = getattr(a, "gpus", "auto")
    gpus_explicit = bool(getattr(a, "_gpus_explicit", False))
    dev_explicit = bool(getattr(a, "_device_explicit", False))
    if not gpus_explicit and dev_explicit and raw_device not in ("auto", "cuda"):
        gpus = []
        stage_device = raw_device
    else:
        g_spec = str(raw_gpus).strip() if raw_gpus is not None else ""
        if g_spec.lower() == "auto":
            try:
                gpus = parse_gpus("auto")
            except QuantizeError:
                gpus = []
        else:
            gpus = parse_gpus(raw_gpus)
        if gpus:
            stage_device = "cuda:0"
        elif raw_device == "auto":
            stage_device = detect_best_device()
        else:
            stage_device = raw_device

    try:
        fitq_fmt = normalize_format_arg(getattr(a, "format", None), default=DEFAULT_FORMAT)
    except ValueError as e:
        raise QuantizeError(str(e)) from None
    raw_starts = getattr(a, "starts", None)

    try:
        opts = parse_targeting_options(a)
    except PlanError as e:
        raise QuantizeError(str(e)) from None

    fast_conversion = bool(opts.get("fast_conversion", False))
    starts = 1 if raw_starts is None else int(raw_starts)
    if starts not in (1, 2, 4):
        raise QuantizeError(f"--starts must be 1, 2, or 4, got {starts!r}")
    if starts != 1 and fitq_fmt != "2.0-dev":
        raise QuantizeError(f"--starts {starts} requires --format 2.0-dev (FITQ 1.0 uses starts=1)")

    valid_tbl = automap.valid_table_modes(fitq_fmt)
    if opts["table"] not in valid_tbl:
        raise QuantizeError(
            f"--table {opts['table']!r} is not supported for --format {fitq_fmt!r}; expected one of {valid_tbl}"
        )
    valid_emb = automap.valid_embedding_modes(fitq_fmt)
    if opts["embedding"] not in valid_emb:
        raise QuantizeError(
            f"--embedding {opts['embedding']!r} is not supported for --format {fitq_fmt!r}; expected one of {valid_emb}"
        )
    raw_head = getattr(a, "head", None)
    head_override = _validate_end_opt("head", raw_head, fitq_fmt, ("plain8", "int8row", "exact", "packed4")) if raw_head is not None else None
    raw_mtp_code = getattr(a, "mtp_code", None)
    if raw_mtp_code is not None:
        if opts["mtp"] != "keep":
            raise QuantizeError("--mtp-code requires --mtp keep")
        mtp_code_val: str | None = _validate_end_opt("mtp-code", raw_mtp_code, fitq_fmt, ("packed4", "asshipped"))
    else:
        mtp_code_val = None
    raw_seed = getattr(a, "seed", 0)
    if isinstance(raw_seed, bool):
        raise QuantizeError(f"--seed must be an integer, got {raw_seed!r}")
    seed_val = int(raw_seed)
    seed_explicit = bool(getattr(a, "_seed_explicit", False)) or seed_val != 0

    validate_targeting_opts(
        opts,
        width_map=a.width_map,
        require_context_for_vram=True,
        error_cls=QuantizeError,
    )
    personalize_sha256: str | None = None
    personal_is_prebuilt: bool = False
    if opts.get("personalize"):
        personalize_sha256, personal_is_prebuilt = _hash_personal_data_source(
            opts["personalize"], error_cls=QuantizeError,
        )
    if a.calib_rows is not None:
        _parse_int_opt("--calib-rows", a.calib_rows, lo=1)
    calib_bs = _parse_int_opt("--calib-bs", getattr(a, "calib_bs", None), lo=1)
    if getattr(a, "coverage_rows", None) is not None:
        _parse_int_opt("--coverage-rows", a.coverage_rows, lo=0)
    raw_long_rows = _parse_int_opt("--long-calib-rows", getattr(a, "long_calib_rows", None), lo=0)
    req_long_seq_len = _parse_int_opt(
        "--long-seq-len", getattr(a, "long_seq_len", text_ingest.DEFAULT_LONG_CALIB_SEQ_LEN),
        lo=16, default=text_ingest.DEFAULT_LONG_CALIB_SEQ_LEN,
    )
    assert req_long_seq_len is not None
    req_seq_len = _parse_int_opt("--seq-len", getattr(a, "seq_len", 2048), lo=16, allow_auto=True)
    smt_parsed = _parse_int_opt("--sensitivity-max-tokens", getattr(a, "sensitivity_max_tokens", "1024"), lo=2, default=1024, allow_auto=True)
    sens_max_tokens_arg = "auto" if smt_parsed is None else str(smt_parsed)
    _parse_int_opt("--threads", a.threads, lo=1)
    if getattr(a, "low_disk", False) and a.keep_work:
        raise QuantizeError(
            "--low-disk and --keep-work are mutually exclusive: --low-disk deletes layer checkpoints during final assembly"
        )
    offload_mode = str(getattr(a, "offload_experts", "auto") or "auto")
    offload_chunk = _parse_int_opt("--offload-expert-chunk", getattr(a, "offload_expert_chunk", None), lo=1)
    expert_source = str(getattr(a, "expert_source", "auto") or "auto").strip().lower()
    if expert_source not in ("auto", "mmap", "copy"):
        raise QuantizeError(f"--expert-source must be one of ('auto', 'mmap', 'copy'), got {expert_source!r}")
    pack_mode = str(getattr(a, "pack_mode", DEFAULT_PACK_MODE) or DEFAULT_PACK_MODE).strip().lower()
    if pack_mode not in ("pack", "single-doc"):
        raise QuantizeError(f"--pack-mode must be 'pack' or 'single-doc', got {pack_mode!r}")
    sw_parsed = _parse_int_opt("--stream-wave-size", str(getattr(a, "stream_wave_size", "auto") or "auto").strip(), lo=1, allow_auto=True)
    stream_wave_size = "auto" if sw_parsed is None else str(sw_parsed)
    clean_shard = str(getattr(a, "clean_shard", "auto") or "auto").strip()
    if clean_shard.lower() in ("auto", "off"):
        clean_shard = clean_shard.lower()
    else:
        cs_parts = clean_shard.split("/")
        if len(cs_parts) != 2 or not all(p.strip().isdigit() for p in cs_parts):
            raise QuantizeError(f"--clean-shard must be 'auto', 'off', or 'I/N', got {clean_shard!r}")
        cs_i, cs_n = int(cs_parts[0]), int(cs_parts[1])
        if not (0 <= cs_i < cs_n):
            raise QuantizeError(f"--clean-shard {clean_shard!r}: expected 0 <= I < N")
        if len(gpus) > 1:
            raise QuantizeError("--clean-shard I/N cannot be combined with multi-GPU --gpus (use --clean-shard auto|off)")
        clean_shard = f"{cs_i}/{cs_n}"
    raw_max_host_ram = getattr(a, "max_host_ram", None)
    max_host_ram_bytes: int | None = None
    if raw_max_host_ram is not None and str(raw_max_host_ram).strip() != "":
        from fitq.convert.runner import parse_byte_size
        try:
            max_host_ram_bytes = parse_byte_size(raw_max_host_ram)
        except ValueError as e:
            raise QuantizeError(f"--max-host-ram: {e}") from None
    offload_argv: list[str] = []
    if offload_mode != "auto":
        offload_argv += ["--offload-experts", offload_mode]
    if offload_chunk is not None:
        offload_argv += ["--offload-expert-chunk", str(int(offload_chunk))]
    if expert_source != "auto":
        offload_argv += ["--expert-source", expert_source]

    parsed_text, text_is_prebuilt, used_default_text, used_bundled_default = _validate_text_inputs(a.text, a.domain_weights)
    if used_default_text:
        if used_bundled_default:
            print(
                "[fitq quantize] no --calib supplied; using bundled 7-domain default calibration corpus "
                "(agentic/code/chat/multilingual/stem/long_context/structured; pass --calib for custom data)",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"[fitq quantize] no --calib supplied; using default public calibration dataset "
                f"{DEFAULT_CALIB_TEXT} (pass --calib with domain-matched data for best quality)",
                file=sys.stderr,
                flush=True,
            )

    from fitq.convert.settings import SettingsError, for_model
    try:
        st = for_model(model_dir, opts["model_settings"])
    except SettingsError as e:
        raise QuantizeError(str(e)) from None

    out_dir = Path(a.out)
    out_res = out_dir.resolve()
    work_dir = Path(a.work) if a.work else out_res.with_name(out_res.name + ".work")

    # Inspect model headers via automap/memory (zero weights loaded)
    try:
        info = (
            automap.inspect_model(model_dir, model_settings=opts["model_settings"])
            if fitq_fmt == "1.0"
            else automap.inspect_model(model_dir, model_settings=opts["model_settings"], fmt=fitq_fmt)
        )
    except automap.AutoMapError as e:
        raise QuantizeError(str(e)) from None

    total_params = info["total_params"]
    is_moe = bool(info["is_moe"] or st.moe)
    lp_info = info.get("loop_passes")
    is_looped = _is_looped_architecture(info, st=st, model_dir=model_dir)

    enforce_prefer_speed_moe(opts["prefer_speed"], is_moe, error_cls=QuantizeError)

    quality = opts["quality"]
    all_roles_pinned = _is_all_model_roles_pinned(info, opts.get("role_widths"))
    per_expert_opt = getattr(a, "per_expert", None)
    if per_expert_opt is True and not is_moe:
        raise QuantizeError("--per-expert is only supported on MoE models")

    # Auto mixed-width allocation when --vram, --size/--target-gb, --bpw, --sensitivity DIR, or all-pinned --role-widths is used
    auto_map_doc: dict | None = None
    auto_map_summary: dict | None = None
    effective_width_map: str | None = a.width_map
    has_sizing_target = any(opts[k] is not None for k in ("vram_gib", "target_gb", "bpw"))
    needs_automap = (a.width_map is None) and (
        has_sizing_target or opts["sensitivity"] is not None or opts.get("personalize") is not None
        or (all_roles_pinned and opts["bits"] is None)
    )
    eff_allow_lowbit = True if fitq_fmt == "2.0-dev" else bool(a.allow_lowbit)

    if needs_automap:
        eff_bpw = None if (all_roles_pinned and not has_sizing_target) else (4.0 if not has_sizing_target else opts["bpw"])
        am_kw = build_automap_kwargs(
            opts,
            bpw=eff_bpw,
            per_expert=per_expert_opt if (opts["sensitivity"] is not None or per_expert_opt is False) else None,
            allow_lowbit=eff_allow_lowbit,
        )
        if fitq_fmt != "1.0":
            am_kw["fmt"] = fitq_fmt
        try:
            gen = automap.generate(model_dir, **am_kw)
        except (automap.AutoMapError, ValueError) as e:
            raise QuantizeError(str(e)) from None
        auto_map_doc = gen["width_map"]
        auto_map_path = work_dir / "auto_width_map.json"
        auto_map_summary = {**gen["summary"], "path": str(auto_map_path)}
        effective_width_map = str(auto_map_path)
        resolved_bits = (
            automap.nearest_valid_bits(auto_map_summary["target_bpw"])
            if fitq_fmt == "1.0"
            else automap.nearest_valid_bits(auto_map_summary["target_bpw"], fmt=fitq_fmt)
        )
        am_disk_gb = float(auto_map_summary.get("disk_gb", auto_map_summary["predicted_gb"]))
        sz_mode = (
            "auto_vram" if opts["vram_gib"] is not None
            else ("auto_target_gb" if opts["target_gb"] is not None
                  else ("role_widths" if (all_roles_pinned and not has_sizing_target) else "auto_bpw"))
        )
        sizing = {
            "mode": sz_mode,
            "bits": resolved_bits,
            "target_bpw": auto_map_summary["target_bpw"],
            "predicted_bpw": auto_map_summary["predicted_bpw"],
            "predicted_gb": auto_map_summary["predicted_gb"],
            "disk_gb": am_disk_gb,
            "gpu_weights_gb": float(auto_map_summary.get("gpu_weights_gb", am_disk_gb)),
            "host_table_gb": float(auto_map_summary.get("host_table_gb", 0.0)),
            "est_disk_gib": round(am_disk_gb * 1e9 / float(1 << 30), 4),
            "text_gpu_vram_gib": auto_map_summary["text_gpu_vram_gib"],
            "auto_width_map": str(auto_map_path),
        }
    elif opts["bits"] is not None:
        try:
            norm = parse_bits(opts["bits"], snapshot=fitq_fmt)
        except ValueError as e:
            raise QuantizeError(f"--bits: {e}") from None
        est_gib = round(float(total_params or 0) * (float(norm) / 8.0) * 1.04 / float(1 << 30), 4)
        sizing = {"mode": "uniform_bits", "bits": norm, "target_bpw": float(norm), "est_disk_gib": est_gib}
    else:
        est_gib = round(float(total_params or 0) * (4.0 / 8.0) * 1.04 / float(1 << 30), 4)
        sizing = {"mode": "width_map" if a.width_map else "default", "bits": 4, "target_bpw": 4.0, "est_disk_gib": est_gib}

    raw_sens_method = str(opts.get("sensitivity_method") or "auto").strip().lower()
    sens_method = _resolve_sensitivity_method(
        raw_sens_method, fitq_fmt=fitq_fmt, is_looped=is_looped, error_cls=QuantizeError,
    )
    legacy_tier = "fast" if quality == "fast" else ("max" if quality == "max" else ("standard" if opts["quality_explicit"] else "balanced"))
    can_auto_sens = (
        ((not opts["quality_explicit"]) or quality in ("fast", "max"))
        and opts["sensitivity"] is None and a.width_map is None
        and opts["bits"] is None and not all_roles_pinned
    )
    uses_looped_hybrid = (fitq_fmt == "2.0-dev" and sens_method == "hybrid" and can_auto_sens)
    if uses_looped_hybrid and raw_sens_method == "auto":
        print(
            "[fitq quantize] looped architecture detected: selecting fast finite-probe + 1-bwd Fisher hybrid "
            "sensitivity (pass --sensitivity-method legacy or fisher to override)",
            file=sys.stderr, flush=True,
        )
    uses_dense_structural = (
        fitq_fmt == "2.0-dev"
        and (not is_moe)
        and (not is_looped)
        and raw_sens_method == "auto"
        and can_auto_sens
        and (opts.get("personalize") is None)
    )
    if uses_dense_structural:
        sens_method = "fast"
    uses_fisher_sens = (fitq_fmt == "2.0-dev" and sens_method == "fisher" and can_auto_sens)
    uses_smart_moe = (not uses_fisher_sens) and (not uses_looped_hybrid) and (not uses_dense_structural) and (not is_looped) and _should_use_smart_moe(
        fitq_fmt=fitq_fmt, is_moe=is_moe, preset=legacy_tier, target_bpw=sizing.get("target_bpw"),
        has_explicit_sens=(opts["sensitivity"] is not None), has_width_map=(a.width_map is not None),
        has_bits=(opts["bits"] is not None), all_roles_pinned=all_roles_pinned,
    )
    uses_floorless_dense_balanced = (
        uses_dense_structural
        or (
            (not uses_fisher_sens) and (not uses_looped_hybrid)
            and (fitq_fmt == "2.0-dev" and (not is_moe) and legacy_tier == "balanced")
        )
    )
    runs_auto_sensitivity = (
        (not uses_fisher_sens) and (not uses_looped_hybrid)
        and (legacy_tier in ("max", "balanced"))
        and opts["sensitivity"] is None and a.width_map is None
        and opts["bits"] is None and not all_roles_pinned and not uses_smart_moe
        and not uses_floorless_dense_balanced
    )
    if per_expert_opt is True and opts["sensitivity"] is None and not (uses_fisher_sens or uses_looped_hybrid or runs_auto_sensitivity or uses_smart_moe):
        raise QuantizeError(
            "--per-expert requires per-domain routing counts from sensitivity "
            "(omit fixed --bits/--width-map or pass --sensitivity DIR containing route_counts)"
        )

    # Lowbit safety gate: enforced on frozen FITQ 1.0 (< 3.0 bpw); retired on FITQ 2.0-dev (warn < 1.5 bpw)
    needs_lowbit = False
    lowbit_params = 0
    if auto_map_summary is not None:
        needs_lowbit = bool(auto_map_summary.get("needs_lowbit", False))
        lowbit_params = int(auto_map_summary.get("lowbit_params", 0))
    elif a.width_map is None and float(sizing["bits"]) < 3.0 and (total_params or 0) > LOWBIT_GATE_WEIGHTS:
        needs_lowbit = True
        lowbit_params = int(total_params or 0)

    if fitq_fmt == "1.0":
        enforce_lowbit_gate(needs_lowbit, lowbit_params, bool(a.allow_lowbit), error_cls=QuantizeError)
    else:
        tgt_b = float(sizing.get("target_bpw") or sizing.get("bits") or 4.0)
        if tgt_b < LOWBIT_WARN_BPW_20:
            print(
                f"[fitq convert] WARNING: very low bitrate ({tgt_b:.2f} bpw < {LOWBIT_WARN_BPW_20:.1f} bpw); "
                "verify output quality with --eval",
                file=sys.stderr,
                flush=True,
            )

    # D2: Automatic MoE expert coverage sampling when --coverage is omitted
    if is_moe:
        eff_coverage = a.coverage if a.coverage is not None else "auto"
    else:
        if a.coverage is not None:
            raise QuantizeError("--coverage is for MoE models only")
        eff_coverage = None

    # Rounding & effort: --fast-conversion keeps 1-Bwd Fisher + 2-sided H_out and enables 1/2 beams (KNEE_SAFE_KEEP)
    is_fixed_width = (opts["bits"] is not None or a.width_map is not None)
    rounding_mode = "onesided" if (quality == "fast" and not fast_conversion) else "twosided"
    raw_effort = getattr(a, "effort", None)
    if raw_effort is not None:
        eff_effort: str | None = str(raw_effort).strip()
        if not eff_effort:
            raise QuantizeError("--effort must be a non-empty effort label (e.g. 1x, 2x, keep<N>)")
        effort_auto = False
    elif fitq_fmt == "1.0" and quality == "max":
        eff_effort = "2x"
        effort_auto = True
    elif fitq_fmt == "2.0-dev" and (fast_conversion or quality == "fast"):
        eff_effort = "fast"
        effort_auto = True
    else:
        eff_effort = None
        effort_auto = False

    stages: list[dict] = []

    # Stage 0 (D1): Calibration text ingestion when --text is raw .jsonl / .txt / dir / cat=path / hf:dataset
    if a.calib_rows is not None:
        eff_calib_rows = int(a.calib_rows)
    elif quality == "max" or (fitq_fmt == "2.0-dev" and quality != "fast" and not fast_conversion):
        eff_calib_rows = DEFAULT_FITQ2_BASE_CALIB_ROWS
    elif is_moe:
        eff_calib_rows = DEFAULT_MOE_BASE_CALIB_ROWS
    else:
        eff_calib_rows = DEFAULT_DENSE_CALIB_ROWS

    from fitq.text.schema import detect_sparse_attention_threshold, recommended_seq_len

    hout_rows: int | None = None
    eff_base_rows: int = eff_calib_rows
    eff_extra_cov: int = 0
    s_sparse = detect_sparse_attention_threshold(model_dir)
    eff_seq_len: int = recommended_seq_len(model_dir, default=2048) if req_seq_len is None else int(req_seq_len)
    model_max_pos = _model_max_position_embeddings(model_dir)
    eff_long_seq_len = min(req_long_seq_len, model_max_pos) if model_max_pos is not None else req_long_seq_len
    eff_long_rows = (
        int(raw_long_rows)
        if raw_long_rows is not None
        else (text_ingest.DEFAULT_LONG_CALIB_ROWS if fitq_fmt == "2.0-dev" else 0)
    )
    if eff_long_seq_len <= eff_seq_len:
        eff_long_rows = 0
    if text_is_prebuilt:
        effective_text_dir = Path(parsed_text[0][1])
        pre_total, pre_base, pre_seq_len = _peek_prebuilt_calib_meta(effective_text_dir)
        if pre_seq_len is not None:
            eff_seq_len = pre_seq_len
        pre_long_seq_len = 0
        try:
            _pm_pre = json.loads((effective_text_dir / "manifest.json").read_text(encoding="utf-8"))
            if int(_pm_pre.get("long_rows") or 0) > 0:
                pre_long_seq_len = int(_pm_pre.get("long_seq_len") or 0)
        except Exception:
            pass
        if s_sparse is not None and max(eff_seq_len, pre_long_seq_len) <= s_sparse:
            print(
                f"[fitq quantize] WARNING: sparse-indexer model has S_sparse={s_sparse} tokens, but effective "
                f"seq_len={eff_seq_len} <= {s_sparse} (attention stays in dense fallback); pass --seq-len auto or >= {recommended_seq_len(model_dir)} to activate sparse indexing.",
                file=sys.stderr, flush=True,
            )
        # P0-1: When prebuilt calib dir packs base + extra coverage rows for MoE auto-coverage,
        # hout MUST run on exact base_rows matching driver.py's calib_n!
        if is_moe and eff_coverage == "auto" and pre_base is not None:
            hout_rows = pre_base
            eff_base_rows = pre_base
            eff_extra_cov = max(0, pre_total - pre_base) if pre_total is not None else 0
        elif pre_total is not None:
            hout_rows = pre_total
            eff_base_rows = pre_total
        # Validate prebuilt calibration manifest/masks and refuse stitched rows on hybrid/SSM models unless --pack-mode pack.
        try:
            _pm = text_ingest._verify_prebuilt_calib_dir(effective_text_dir)
        except text_ingest.IngestError as e:
            raise QuantizeError(str(e)) from None
        calib_sources_sha256 = hashlib.sha256(
            json.dumps(
                {
                    "prebuilt": True,
                    "files": _pm.get("files"),
                    "domain_weights": _pm.get("domain_weights"),
                    "ingest_signature": _pm.get("ingest_signature"),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        _b_st = int(_pm.get("base_stitched_rows") or 0)
        if _b_st > 0:
            from fitq.text.schema import detect_conv_seam_width
            _is_hybrid_or_ssm = (detect_conv_seam_width(model_dir, default=1) > 1) or bool(info.get("loop_passes"))
            if _is_hybrid_or_ssm and pack_mode != "pack":
                raise QuantizeError(
                    f"prebuilt calibration dir {effective_text_dir} contains "
                    f"{_b_st}/{_pm.get('base_rows', _pm.get('rows', '?'))} stitched base row(s) across document boundaries, "
                    "which corrupts recurrent/linear-attention state; re-ingest with --pack-mode single-doc "
                    "(or pass --pack-mode pack explicitly to override)"
                )
            print(
                f"[fitq quantize] WARNING: prebuilt calibration dir {effective_text_dir} contains "
                f"{_b_st}/{_pm.get('base_rows', _pm.get('rows', '?'))} stitched base row(s) across document "
                f"boundaries; prefer unbroken single-document rows >= {eff_seq_len} tokens.",
                file=sys.stderr,
                flush=True,
            )
    else:
        if s_sparse is not None and max(eff_seq_len, eff_long_seq_len if eff_long_rows > 0 else 0) <= s_sparse:
            print(
                f"[fitq quantize] WARNING: sparse-indexer model has S_sparse={s_sparse} tokens, but --seq-len={eff_seq_len} "
                f"<= {s_sparse} (attention stays in dense fallback); pass --seq-len auto or >= {recommended_seq_len(model_dir)} to activate sparse indexing.",
                file=sys.stderr, flush=True,
            )
        effective_text_dir = work_dir / "calib"
        hout_rows = eff_calib_rows
        eff_base_rows = eff_calib_rows
        if is_moe and eff_coverage == "auto":
            if getattr(a, "coverage_rows", None) is not None:
                eff_extra_cov = int(a.coverage_rows)
            elif a.calib_rows is None:
                eff_extra_cov = _auto_moe_coverage_rows(model_dir, eff_seq_len, eff_calib_rows)
            else:
                eff_extra_cov = eff_calib_rows
        else:
            eff_extra_cov = 0
        eff_domain_weights = (
            a.domain_weights
            if a.domain_weights is not None
            else (dict(text_ingest.DEFAULT_CALIB_DOMAIN_WEIGHTS) if used_bundled_default else None)
        )
        eff_text_specs = list(a.text) if a.text else [parsed_text[0][1]]
        try:
            _raw_src_meta, _ = text_ingest._fingerprint_sources(parsed_text)
        except text_ingest.IngestError as e:
            raise QuantizeError(str(e)) from None
        calib_sources_sha256 = hashlib.sha256(
            json.dumps(_raw_src_meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        ingest_meta = {
            "specs": eff_text_specs,
            "model": str(model_dir),
            "out": str(effective_text_dir),
            "rows": eff_calib_rows,
            "extra_coverage_rows": eff_extra_cov,
            "seq_len": eff_seq_len,
            "domain_weights": eff_domain_weights,
            "seed": int(seed_val),
            "pack_mode": pack_mode,
            "no_stitch": bool(getattr(a, "no_stitch", False)),
            "pad_coverage_from_default": not bool(getattr(a, "no_coverage_pad", False)),
            "trust_remote_code": bool(getattr(a, "trust_remote_code", False)),
        }
        if eff_long_rows > 0:
            ingest_meta["long_rows"] = eff_long_rows
            ingest_meta["long_seq_len"] = eff_long_seq_len
        stages.append({
            "name": "ingest",
            "module": "fitq.text.ingest",
            "argv": ["--json-config", json.dumps(ingest_meta, sort_keys=True)],
            "config": ingest_meta,
        })

    # Budget-matched probe pair auto-selection on FITQ 2.0-dev when --probe-pair was not explicitly given
    # (preserves FITQ 1.0 default t2p5_t5 unchanged).
    eff_probe_pair = (
        select_probe_pair_for_budget(sizing.get("target_bpw"), fmt=fitq_fmt)
        if (fitq_fmt == "2.0-dev" and not opts.get("probe_pair_explicit", False))
        else str(opts["probe_pair"])
    )

    # Sensitivity (1-bwd Fisher, looped fast hybrid, Smart MoE, or legacy 2-point) + optional personal-calibration
    sens_stages, effective_width_map = _build_all_sensitivity_stages(
        uses_fisher_sens=uses_fisher_sens, uses_looped_hybrid=uses_looped_hybrid,
        uses_smart_moe=uses_smart_moe, runs_auto_sensitivity=runs_auto_sensitivity,
        personal_data=opts.get("personalize"), personal_is_prebuilt=personal_is_prebuilt,
        model_dir=model_dir, effective_text_dir=effective_text_dir, work_dir=work_dir,
        effective_width_map=effective_width_map, stage_device=stage_device, gpus=gpus,
        quality=quality, opts=opts, offload_argv=offload_argv, eff_seq_len=eff_seq_len,
        eff_calib_rows=eff_calib_rows, eff_base_rows=eff_base_rows, pack_mode=pack_mode,
        no_stitch=bool(getattr(a, "no_stitch", False)), trust_remote_code=bool(getattr(a, "trust_remote_code", False)),
        eff_probe_pair=eff_probe_pair, seed_explicit=seed_explicit, seed_val=seed_val,
        max_host_ram_bytes=max_host_ram_bytes, starts=starts, sens_max_tokens_arg=sens_max_tokens_arg,
        stream_wave_size=stream_wave_size, clean_shard=clean_shard,
        per_expert_opt=per_expert_opt, eff_allow_lowbit=eff_allow_lowbit, fitq_fmt=fitq_fmt,
    )
    stages.extend(sens_stages)

    # Stage 1: H_out statistics (skipped on --quality fast or when precomputed --hout is provided)
    hout_dir = Path(a.hout) if a.hout else (work_dir / "hout")
    hout_built_here = rounding_mode == "twosided" and a.hout is None
    n_est_rows = hout_rows if hout_rows is not None else eff_calib_rows
    n_layers_i = int(info.get("n_layers") or 1)
    lp_dict = lp_info if isinstance(lp_info, dict) else {}
    n_apps_i = int(info.get("n_apps") or sum(int(lp_dict.get(l, 1)) for l in range(n_layers_i)))
    hc_mult = int(info.get("hc_mult") or 1)
    has_history = bool(info.get("has_history", False))
    carry_mult = info.get("carry_mult")
    if hout_built_here:
        h_dim_i = int(info.get("hidden_size") or 4096)
        est_hout_seg = _estimate_hout_segment(
            n_layers=n_layers_i, hidden_size=h_dim_i, total_params=int(total_params or 0),
            is_looped=is_looped, has_history=has_history, is_moe=is_moe,
            max_gram_dim=int(info.get("max_linear_dim") or 0),
            gpus=gpus, stage_device=stage_device,
        )
        hout_row_chunk = _select_hout_row_chunk(
            work_dir, n_layers=n_layers_i, hidden_size=h_dim_i, n_rows=n_est_rows, seq_len=eff_seq_len,
            is_looped=is_looped, has_history=has_history, hc_mult=hc_mult, carry_mult=carry_mult,
            n_apps=n_apps_i, segment=est_hout_seg,
        )
        hout_argv = _hout_cmd(
            model_dir, effective_text_dir, hout_dir, stage_device, int(a.threads),
            hout_row_chunk, hout_rows, opts["model_settings"], offload_argv,
            width_map=effective_width_map, segment=a.hout_segment,
        )
        hout_stage: dict = {"name": "hout", "module": "fitq.convert.hout", "argv": hout_argv}
        mg_hout = _build_hout_waves_plan(
            work_dir=work_dir, hout_dir=hout_dir, model_dir=model_dir, effective_text_dir=effective_text_dir,
            gpus=gpus, stage_device=stage_device, threads=int(a.threads), hout_row_chunk=hout_row_chunk,
            hout_rows=hout_rows, n_est_rows=n_est_rows, n_apps=n_apps_i, seq_len=eff_seq_len,
            hidden_size=h_dim_i, hc_mult=hc_mult, is_looped=is_looped, model_settings=opts["model_settings"],
            has_history=has_history, carry_mult=carry_mult, segment=est_hout_seg,
            defer_disk_error=(not bool(a.dry_run)) and (work_dir / "pipeline_state.json").is_file(),
            offload_argv=offload_argv,
            width_map=effective_width_map, segment_arg=a.hout_segment, keep_work=bool(a.keep_work),
            per_layer_hout_bytes=(int(info["hout_dense_matrix_bytes"]) // max(1, n_layers_i) if info.get("hout_dense_matrix_bytes") else None))
        if mg_hout is not None:
            if mg_hout.get("mode") == "deferred_disk_error":
                hout_stage["disk_error"] = mg_hout["error"]
            else:
                hout_stage["multi_gpu"] = mg_hout
        stages.append(hout_stage)

    # Stage 2: FITQ conversion
    head_default = rules.HEAD_FAST_DEFAULT if info.get("lm_head_16_aligned", True) else "int8row"
    head_width = (
        head_override
        if head_override is not None
        else (str(auto_map_summary.get("head_width") or head_default) if auto_map_summary is not None else head_default)
    )
    conv_out, conv_work = out_dir, work_dir
    eff_calib_bs = _compute_calib_bs(eff_seq_len)
    if calib_bs is not None:
        eff_calib_bs = min(eff_calib_bs, int(calib_bs))
    conv_argv = [
        "--model", str(model_dir), "--text", str(effective_text_dir), "--bits", str(sizing["bits"]),
        "--format", fitq_fmt, "--out", str(conv_out), "--work", str(conv_work),
        "--device", stage_device, "--threads", str(a.threads), "--calib-bs", str(eff_calib_bs),
        "--rounding", rounding_mode, "--protect", "auto", "--head", head_width,
        "--vision", _VISION_TO_DRIVER[opts["vision"]], "--mtp", _MTP_TO_DRIVER[opts["mtp"]],
        "--quality-rows", "0", "--keep-work" if a.keep_work else "--defer-work-cleanup",
    ]
    if mtp_code_val is not None:
        conv_argv += ["--mtp-code", mtp_code_val]
    if seed_explicit:
        conv_argv += ["--seed", str(seed_val)]
    if fitq_fmt == "2.0-dev" or starts != 1:
        conv_argv += ["--starts", str(starts)]
    raw_shard_gb = str(getattr(a, "shard_gb", "auto") if getattr(a, "shard_gb", None) is not None else "auto").strip().lower()
    if raw_shard_gb == "auto":
        est_disk_gib = float(sizing.get("est_disk_gib") or 0.0)
        if est_disk_gib <= 0.0:
            raw_gb = float(sizing.get("disk_gb") or sizing.get("predicted_gb") or 0.0)
            if raw_gb > 0.0:
                est_disk_gib = raw_gb * 1e9 / float(1 << 30)
            elif sizing.get("gpu_weights_gb") or sizing.get("host_table_gb"):
                est_disk_gib = (float(sizing.get("gpu_weights_gb") or 0.0) + float(sizing.get("host_table_gb") or 0.0)) * 1e9 / float(1 << 30)
        eff_shard_gb = 4.0 if (fitq_fmt == "2.0-dev" and est_disk_gib > 8.0) else 0.0
    else:
        try:
            eff_shard_gb = float(raw_shard_gb)
        except ValueError:
            raise QuantizeError(f"--shard-gb {raw_shard_gb!r}: expected 'auto', '0', or a positive GiB float") from None
        if not math.isfinite(eff_shard_gb) or eff_shard_gb < 0.0:
            raise QuantizeError(f"--shard-gb {raw_shard_gb!r}: must be >= 0")
        if eff_shard_gb > 0.0 and fitq_fmt != "2.0-dev":
            raise QuantizeError(f"--shard-gb {eff_shard_gb}: sharded storage requires --format 2.0-dev (got {fitq_fmt!r})")
    if eff_shard_gb > 0.0:
        conv_argv += ["--shard-gb", f"{eff_shard_gb:g}"]
    if opts["embedding"] != "int8row":
        conv_argv += ["--embedding", opts["embedding"]]
    if getattr(a, "low_disk", False):
        conv_argv.append("--low-disk")
    if offload_argv:
        conv_argv += offload_argv
    if is_moe and not is_looped:
        conv_argv.append("--capture-spill")
    if info.get("has_table"):
        conv_argv += ["--table", opts["table"]]
    if opts["model_settings"]:
        conv_argv += ["--model-settings", opts["model_settings"]]
    if eff_coverage is not None:
        conv_argv += ["--coverage", str(eff_coverage)]
        if is_moe and eff_coverage == "auto":
            if eff_base_rows > 0:
                conv_argv += ["--moe-cover-cap", f"{1.0 + float(eff_extra_cov) / float(eff_base_rows):.12g}"]
            if (d_in_cov := int(info.get("hidden_size") or 0)) > 0:
                conv_argv += ["--moe-cover-n", str(max(256, 2 * d_in_cov))]
    if rounding_mode == "twosided":
        conv_argv += ["--hout", str(hout_dir)]
        if hout_built_here:
            conv_argv += ["--hout-sums", "split", "--hout-internal"]
        elif (man_h := Path(hout_dir) / "manifest.json").is_file():
            try:
                h_doc = json.loads(man_h.read_text(encoding="utf-8"))
                h_sums = (h_doc.get("arith") or {}).get("sums") if isinstance(h_doc, dict) else None
                if h_sums in ("split", "bf16"):
                    conv_argv += ["--hout-sums", str(h_sums)]
            except (OSError, json.JSONDecodeError):
                pass
    if effective_width_map:
        conv_argv += ["--width-map", str(effective_width_map)]
    has_split_groups = bool(auto_map_summary is not None and auto_map_summary.get("per_expert"))
    if not has_split_groups and a.width_map is not None:
        try:
            wm_doc = json.loads(Path(a.width_map).read_text(encoding="utf-8"))
            wm_groups = wm_doc.get("groups") if isinstance(wm_doc, dict) else None
            if isinstance(wm_groups, dict):
                has_split_groups = any(re.search(r"\.experts\.\d+\.(gate_up|down)$", str(k)) for k in wm_groups)
        except (OSError, json.JSONDecodeError):
            pass
    if has_split_groups:
        conv_argv.append("--allow-split-groups")
    if a.allow_lowbit or needs_lowbit or fitq_fmt == "2.0-dev":
        conv_argv.append("--allow-lowbit")
    if opts.get("single_node"):
        conv_argv.append("--single-node")
    applied_effort: str | None = None
    if eff_effort is not None:
        base_code = default_code(sizing["bits"], snapshot=fitq_fmt)
        eff_supported = (eff_effort == "2x" and base_code in ASYM_MAX_EFFORT) or (
            base_code is not None and effort_ok(base_code, eff_effort, snapshot=fitq_fmt)
        )
        if (not effort_auto) or eff_supported:
            conv_argv += ["--effort", eff_effort]
            applied_effort = eff_effort

    conv_stage: dict = {"name": "convert", "module": "fitq.convert.driver", "argv": conv_argv}
    if head_override is not None:
        conv_stage["head_explicit"] = True
    if effort_auto:
        conv_stage["effort_auto"] = True
    if is_looped:
        eff_carry_i = max(1, int(carry_mult)) if carry_mult is not None else max(hc_mult, 9)
        h_dim_l = int(info.get("hidden_size") or 4096)
        long_tok_est = (eff_long_rows * eff_long_seq_len) if eff_long_rows > 0 else 0
        conv_stage["looped_scratch_bytes"] = int(
            (max(0, n_apps_i - n_layers_i) + 2 * eff_carry_i) * (n_est_rows * eff_seq_len + long_tok_est) * h_dim_l * 2
        )
    if len(gpus) > 1:
        cap_shards = ["--capture-shards", str(len(gpus))]
        if is_looped and not is_moe:
            conv_stage["multi_gpu"] = {
                "mode": "looped_single_gpu", "gpus": [gpus[0]], "all_gpus": list(gpus),
                "note": "looped dense conversion runs serially on 1 GPU; H_out and sensitivity use all N GPUs",
            }
        else:
            n_exp = int(info.get("n_experts") or 0)
            if is_moe and n_exp > 0:
                from fitq.convert.families._common import cuda_total_vram_bytes, read_moe_dims

                d_moe, i_moe = read_moe_dims(model_dir, st)
                d_moe = d_moe or int(info.get("hidden_size") or 0)
                vrams = [v for gid in gpus if (v := cuda_total_vram_bytes(f"cuda:{gid}" if str(gid).isdigit() else stage_device)) is not None]
                min_vram = min(vrams) if vrams else cuda_total_vram_bytes(stage_device)
                tap_extra = [
                    "--tap-chunk",
                    str(_compute_moe_tap_chunk(n_exp, len(gpus), hidden_size=d_moe, moe_intermediate_size=i_moe, total_vram_bytes=min_vram)),
                ]
            else:
                tap_extra = []
            if is_moe and not is_looped:
                pipe_k = _compute_moe_pipeline_depth(
                    len(gpus),
                    conv_work,
                    n_rows=eff_base_rows + eff_extra_cov,
                    seq_len=eff_seq_len,
                    hidden_size=int(info.get("hidden_size") or 4096),
                )
                mg_mode, lead_tail, work_tail = (
                    "moe_lead_workers",
                    ["--pipeline", str(pipe_k), "--lead-claim-idle-min", "0", "--lead-claim-grace-min", "0"],
                    [],
                )
            elif not is_looped:
                mg_mode, lead_tail, work_tail = "dense_lead_workers", [], []
            else:
                mg_mode, lead_tail, work_tail = "looped_moe_lead_workers", ["--capture-spill"], ["--capture-spill"]
            conv_stage["multi_gpu"] = {
                "mode": mg_mode, "gpus": list(gpus), "work_dir": str(conv_work),
                "lead": {"gpu": gpus[0], "argv": [*conv_argv, *tap_extra, "--expert-workers", *cap_shards, *lead_tail]},
                "workers": [{"gpu": gid, "argv": [*conv_argv, *tap_extra, "--worker", *cap_shards, *work_tail]} for gid in gpus[1:]],
            }
    stages.append(conv_stage)
    stages.append({"name": "verify", "module": "fitq.verify", "argv": [str(out_dir), "--write-sha256"]})
    if getattr(a, "heal", False):
        if fitq_fmt != "2.0-dev":
            raise QuantizeError("--heal requires FITQ 2.0-dev format (container version 2 with FP32 s_row)")
        from fitq.heal.cli import build_heal_stage_argv
        stages.append({"name": "heal", "module": "fitq.heal.cli", "argv": build_heal_stage_argv(model_dir, out_dir, gpus=gpus, device=stage_device, text_dir=effective_text_dir, work_dir=work_dir, trust_remote_code=bool(getattr(a, "trust_remote_code", False))), **({"gpus": list(gpus)} if len(gpus) > 1 else {})})
    if getattr(a, "eval", False):
        eval_argv = [str(model_dir), str(out_dir), "--out", str(out_dir / "eval_report.json"), *(["--gpus", "auto"] if len(gpus) > 1 else (["--device", stage_device] if stage_device != "auto" else [])), *(["--model-settings", opts["model_settings"]] if opts["model_settings"] else []), *(["--trust-remote-code"] if getattr(a, "trust_remote_code", False) else [])]
        stages.append({"name": "eval", "module": "fitq.eval", "argv": eval_argv, **({"gpus": list(gpus)} if len(gpus) > 1 else {})})

    plan = {
        "format": "fitq-quantize-plan/2", "model": str(model_dir), "model_settings": st.name,
        "moe": is_moe, "looped": is_looped, "total_params": total_params,
        "fast_conversion": fast_conversion, "quality": quality, "device": stage_device, "shard_gb": eff_shard_gb,
        "sensitivity_method": sens_method,
        "sensitivity_mode": opts["sensitivity_mode"], "probe_pair": eff_probe_pair,
        "effort": applied_effort, "prefer_speed": opts["prefer_speed"],
        **({"max_codes": int(opts["max_codes"])} if opts.get("max_codes") is not None else {}),
        **({"max_expert_codes_per_layer": int(opts["max_expert_codes_per_layer"])} if opts.get("max_expert_codes_per_layer") is not None else {}),
        **({"expert_safe_floor": True} if (is_moe and opts.get("expert_safe_floor")) else {}),
        **({"personal_layer_weight": float(opts["personal_layer_weight"])} if opts.get("personal_layer_weight") is not None else {}),
        **({"personalize_sha256": personalize_sha256} if personalize_sha256 else {}),
        "vision": opts["vision"],
        "mtp": opts["mtp"],
        **({"mtp_code": mtp_code_val} if mtp_code_val is not None else {}),
        **({"head": head_override} if head_override is not None else {}),
        **({"seed": seed_val} if seed_explicit else {}),
        "embedding": opts["embedding"], "table": opts["table"],
        **({"role_widths": opts["role_widths"]} if opts.get("role_widths") else {}),
        "tp_safe": opts["tp_safe"], "gpus": gpus,
        "coverage": eff_coverage, "sizing": sizing, "fitq_format": fitq_fmt,
        **({"smart_moe": True} if uses_smart_moe else {}),
        **({"starts": starts} if (fitq_fmt == "2.0-dev" or starts != 1) else {}),
        "out": str(out_dir),
        "work": str(work_dir), "keep_work": bool(a.keep_work), "low_disk": bool(getattr(a, "low_disk", False)),
        **({"max_host_ram_bytes": max_host_ram_bytes} if max_host_ram_bytes is not None else {}),
        "toolchain": _collect_toolchain_metadata(),
        "calib_sources_sha256": calib_sources_sha256,
        "stages": stages,
    }
    if auto_map_summary is not None:
        plan["auto_width_map"] = auto_map_summary

    if not opts["quality_explicit"]:
        if fitq_fmt == "2.0-dev":
            alloc_desc = (
                "fast finite+Fisher hybrid" if uses_looped_hybrid
                else (
                    "structural fast allocation" if uses_dense_structural
                    else ("1-bwd Fisher" if uses_fisher_sens else "direct allocation")
                )
            )
            beam_desc = "fast 1/2 beams" if fast_conversion else "1x beams"
            pers_tag = ", personalized" if opts.get("personalize") else ""
            fc_hint = "" if fast_conversion else "; pass --fast-conversion for faster turnaround (< 0.5% quality cost)"
            print(
                f"[fitq convert] FITQ 2.0 (2-sided H_out, {alloc_desc}, {beam_desc}{pers_tag}, starts={starts}{fc_hint})",
                file=sys.stderr, flush=True,
            )
        else:
            eff_str = f"{applied_effort} effort" if applied_effort else "1x effort"
            print(f"[fitq convert] FITQ 1.0 (two-sided Hessians + {eff_str})", file=sys.stderr, flush=True)
    if (la_warn := _linear_attention_dependency_warning(st, info.get("config"))):
        print(f"[fitq quantize] {la_warn}", file=sys.stderr, flush=True)
    return plan, auto_map_doc


def build_plan(a: argparse.Namespace) -> dict:
    """Validate inputs and construct the deterministic multi-stage execution plan (no filesystem side effects)."""
    plan, _ = _build_plan_with_automap(a)
    return plan


class _ExplicitFlagAction(argparse.Action):
    """Store a flag value while recording ``_<dest>_explicit = True`` on the Namespace."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_{self.dest}_explicit", True)


class _ConvertArgumentParser(argparse.ArgumentParser):
    """Supports positional ``MODEL OUT`` alongside ``--model``/``--out`` and ``--help-all``."""

    def parse_args(self, args=None, namespace=None):
        raw = list(sys.argv[1:] if args is None else args)
        if "--help-all" in raw:
            parser(show_all=True).print_help()
            raise SystemExit(0)
        ns = super().parse_args(raw, namespace)
        pos_m, opt_m = getattr(ns, "model_pos", None), getattr(ns, "model", None)
        pos_o, opt_o = getattr(ns, "out_pos", None), getattr(ns, "out", None)
        if pos_m and opt_m and pos_m != opt_m:
            self.error(f"model specified twice: positional {pos_m!r} and --model {opt_m!r}")
        if pos_o and opt_o and pos_o != opt_o:
            self.error(f"output specified twice: positional {pos_o!r} and --out {opt_o!r}")
        ns.model = opt_m or pos_m
        ns.out = opt_o or pos_o
        if not ns.model:
            self.error("MODEL is required (pass positional MODEL OUT or --model PATH --out DIR)")
        if not ns.out:
            self.error("OUT is required (pass positional MODEL OUT or --model PATH --out DIR)")
        return ns


def parser(*, show_all: bool = False) -> argparse.ArgumentParser:
    H = (lambda text: text) if show_all else (lambda _text: argparse.SUPPRESS)
    p = _ConvertArgumentParser(
        prog="fitq convert",
        description="End-to-end FITQ quantization (single or multi-GPU; alias: fitq quantize).",
        epilog=(None if show_all else "Run 'fitq convert --help-all' for advanced flags."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    g_core = p.add_argument_group("Everyday Options")
    g_core.add_argument("model_pos", nargs="?", default=None, metavar="MODEL",
                        help="Local Hugging Face model directory or Hub repo ID (e.g. Qwen/Qwen3-8B)")
    g_core.add_argument("out_pos", nargs="?", default=None, metavar="OUT",
                        help="Output FITQ model folder (model.fitq + tokenizer/configs)")
    g_core.add_argument("--calib", dest="text", action="append", default=None, metavar="FILE",
                        help="General calibration data replacing the built-in 7-domain pack (.jsonl/.txt/dir/packed/hf:dataset; repeatable)")
    p.add_argument("--text", dest="text", action="append", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    g_core.add_argument("--gpus", default="auto", metavar="auto|IDS", action=_ExplicitFlagAction,
                        help="GPUs to use: auto (default — all visible GPUs, auto-detects CUDA/ROCm/MPS) or IDs (e.g. 0,1)")
    g_core.add_argument("--shard-gb", default="auto", metavar="auto|0|GIB",
                        help="Output sharding in GiB: auto (default: 4 GiB shards when > 8 GiB on 2.0), 0 (single file), or GIB > 0")
    g_core.add_argument("--eval", action="store_true",
                        help="Auto-run fitq verify + held-out fitq eval -> <out>/eval_report.json")
    g_core.add_argument("-y", "--yes", action="store_true",
                        help="Skip confirmation prompt on > 1 hr runs (auto-skipped on non-TTY)")
    g_core.add_argument("--help-all", action="store_true", help=argparse.SUPPRESS)

    g_adv = p.add_argument_group("Advanced")
    add_targeting_arguments(p, hw_group=g_core, opt_group=g_core, adv_group=g_adv)

    def _quantize_bits_arg(raw: str) -> int | float:
        try:
            return parse_bits(raw, snapshot="2.0-dev")
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e)) from None

    _tier1_flags = frozenset({"--bpw", "--size", "--personalize", "--fast-conversion"})
    _tier2_adv_flags = frozenset({
        "--bits", "--max-codes", "--max-expert-codes", "--prefer-speed", "--table", "--embedding",
        "--vision", "--mtp", "--role-widths", "--single-node", "--sensitivity", "--sensitivity-method", "--model-settings",
    })
    for act in p._actions:
        if "--bits" in act.option_strings:
            act.type = _quantize_bits_arg
        elif "--table" in act.option_strings:
            act.choices = list(dict.fromkeys((*automap.VALID_TABLE, *automap.VALID_TABLE_20)))
        elif "--embedding" in act.option_strings:
            act.choices = list(dict.fromkeys((*automap.VALID_EMBEDDING, *automap.VALID_EMBEDDING_20)))
        if not show_all and act.option_strings:
            if not any(o in _tier1_flags for o in act.option_strings) and act.dest not in ("text", "gpus", "shard_gb", "eval", "yes", "help"):
                act.help = argparse.SUPPRESS
        elif show_all and act.option_strings:
            if not any(o in (_tier1_flags | _tier2_adv_flags) for o in act.option_strings) and act.dest not in ("text", "gpus", "shard_gb", "eval", "yes", "help"):
                act.help = argparse.SUPPRESS

    # Backward-compatible aliases + Tier 2 Advanced flags
    p.add_argument("--model", default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    g_adv.add_argument("--format", default=DEFAULT_FORMAT, choices=["2.0-dev", "2.0", "1.0"],
                       help=H("FITQ container format (default: 2.0-dev; '1.0' selects frozen FITQ 1.0)"))
    g_adv.add_argument("--starts", type=int, default=None, choices=[1, 2, 4],
                       help=H("Cyclic multi-start count on 2.0-dev (default: 1; 2 or 4 opt-in)"))
    g_adv.add_argument("--head", default=None, metavar="plain8|fq6|exact",
                       help=H("Output layer (lm_head) storage: plain8, fq6, exact, int8row, or CODE[:EFFORT] (default: auto)"))
    g_adv.add_argument("--mtp-code", default=None, metavar="CODE[:EFFORT]",
                       help=H("MTP drafting block code when --mtp keep (e.g. fq4, fq5, asshipped; default: 4-bit code)"))
    g_adv.add_argument("--seed", type=int, default=0, action=_ExplicitFlagAction, metavar="N",
                       help=H("Random seed for sensitivity probes and rotation signs (default: 0)"))
    g_adv.add_argument("--width-map", default=None, help=H("Explicit mixed-width map JSON (from 'fitq plan --write-map')"))
    g_adv.add_argument("--hout", default=None, help=H("Precomputed H_out statistics dir (skips hout stage)"))
    g_adv.add_argument("--no-per-expert", action="store_false", dest="per_expert", default=None,
                       help=H("MoE only: disable per-expert mixed widths"))
    g_adv.add_argument("--work", default=None, help=H("Work directory (default: <out>.work)"))
    g_adv.add_argument("--keep-work", action="store_true", help=H("Keep work directory after verified completion"))
    g_adv.add_argument("--low-disk", action="store_true", help=H("Delete layer checkpoints during assembly to save disk"))
    g_adv.add_argument("--max-ram", "--max-host-ram", dest="max_host_ram", default=None, metavar="SIZE",
                       help=H("Optional host RAM ceiling (e.g. 64G, 48GiB)"))
    g_adv.add_argument("--device", default="auto", action=_ExplicitFlagAction,
                       help=H("Compute device: auto (default: cuda -> mps -> cpu), cuda, mps, or cpu"))
    g_adv.add_argument("--threads", type=int, default=6, help=H("CPU worker threads (default: 6)"))
    g_adv.add_argument("--calib-rows", type=int, default=None, help=H("Base calibration rows (default: auto)"))
    g_adv.add_argument("--coverage-rows", type=int, default=None, help=H("Extra MoE coverage rows (default: auto)"))
    g_adv.add_argument("--seq-len", default="2048", metavar="auto|N", help=H("Calibration sequence length (default: 2048)"))
    g_adv.add_argument("--long-calib-rows", type=int, default=None, metavar="N",
                       help=H("Optional extra long-context calibration rows (default: 0; e.g. 16)"))
    g_adv.add_argument("--long-seq-len", type=int, default=text_ingest.DEFAULT_LONG_CALIB_SEQ_LEN, metavar="N",
                       help=H(f"Long-context sequence length (default: {text_ingest.DEFAULT_LONG_CALIB_SEQ_LEN})"))
    g_adv.add_argument("--domain-weights", default=None, metavar="CAT=W,...", help=H("Custom calibration domain weights"))
    g_adv.add_argument("--pack-mode", default=DEFAULT_PACK_MODE, choices=("pack", "single-doc"),
                       help=H("Calibration row packing mode: single-doc (default) or pack"))
    g_adv.add_argument("--heal", action="store_true", help=H("Run zero-byte (+0 B) FP32 s_row KL healing on FITQ 2.0 output after verify"))
    g_adv.add_argument("--trust-remote-code", action="store_true", help=H("Allow custom HF model/tokenizer code"))
    g_adv.add_argument("--dry-run", action="store_true", help=H("Validate inputs and print stage plan JSON without running"))

    # Quietly accepted backward-compatible / auto-tuned flags (kept working, omitted from --help)
    p.add_argument("--calib-bs", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--no-stitch", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--no-coverage-pad", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--sensitivity-max-tokens", default="1024", help=argparse.SUPPRESS)
    p.add_argument("--effort", default=None, help=argparse.SUPPRESS)
    p.add_argument("--hout-segment", default=None, help=argparse.SUPPRESS)
    p.add_argument("--coverage", default=None, help=argparse.SUPPRESS)
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"], help=argparse.SUPPRESS)
    p.add_argument("--offload-expert-chunk", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--expert-source", default="auto", choices=("auto", "mmap", "copy"), help=argparse.SUPPRESS)
    p.add_argument("--stream-wave-size", default="auto", help=argparse.SUPPRESS)
    p.add_argument("--clean-shard", default="auto", help=argparse.SUPPRESS)
    p.add_argument("--allow-lowbit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--per-expert", action="store_true", dest="per_expert", default=None, help=argparse.SUPPRESS)
    return p


def _run_ingest_stage(stage: dict) -> int:
    cfg = stage["config"]
    try:
        res = text_ingest.ingest_calibration_text(
            cfg["specs"],
            cfg["model"],
            cfg["out"],
            rows=cfg["rows"],
            extra_coverage_rows=cfg["extra_coverage_rows"],
            seq_len=cfg["seq_len"],
            long_rows=int(cfg.get("long_rows", 0)),
            long_seq_len=int(cfg.get("long_seq_len", text_ingest.DEFAULT_LONG_CALIB_SEQ_LEN)),
            domain_weights=cfg["domain_weights"],
            seed=int(cfg.get("seed", 0)),
            pack_mode=str(cfg.get("pack_mode", DEFAULT_PACK_MODE)),
            no_stitch=bool(cfg.get("no_stitch", False)),
            pad_coverage_from_default=bool(cfg.get("pad_coverage_from_default", True)),
            trust_remote_code=bool(cfg.get("trust_remote_code", False)),
        )
        man = res["manifest"]
        unb = int(man.get("unbroken_rows", man["rows"]))
        st = int(man.get("stitched_rows", 0))
        base_st = int(man.get("base_stitched_rows", 0))
        cov_pad = int(man.get("coverage_padded_rows", 0))
        pad_suffix = f", coverage_padded={cov_pad}" if cov_pad > 0 else ""
        long_r = int(man.get("long_rows") or 0)
        long_s = int(man.get("long_seq_len") or 0)
        long_suffix = f" + {long_r}x{long_s} long_context" if long_r > 0 else ""
        print(
            f"[fitq quantize] ingested {man['rows']}x{man['seq_len']}{long_suffix} calibration rows "
            f"(unbroken={unb}, stitched={st}{pad_suffix}) -> {res['dir']}",
            flush=True,
        )
        if st > 0:
            print(
                f"[fitq quantize] WARNING: calibration text had too few single documents >= {man['seq_len']} tokens "
                f"and stitched {st}/{man['rows']} row(s) across EOS boundaries (base_stitched={base_st}/{man['base_rows']}). "
                f"On hybrid linear-attention/SSM models (e.g. DeltaNet/Mamba), cross-document stitching can degrade "
                f"calibration quality — provide longer documents >= {man['seq_len']} tokens, lower --seq-len, or pass --no-stitch.",
                file=sys.stderr,
                flush=True,
            )
        return 0
    except text_ingest.IngestError as e:
        print(f"fitq quantize: text ingest failed: {e}", file=sys.stderr)
        return 2


def _run_plan_map_stage(
    stage: dict,
    *,
    verify_lowbit_ctx: dict | None = None,
    single_gpu_env: dict[str, str] | None = None,
) -> int:
    """Re-run unified ``automap.generate(..., alloc='sensitivity')`` after ``auto_sensitivity`` completes.

    If any every-token dense unit is assigned a width strictly below its lowest probed width,
    directly measures that unit's real KL at the proposed low width in a clean subprocess and re-solves.
    """
    cfg = stage["config"]
    pm_fmt = str(cfg.get("fitq_format") or "1.0")
    is_sm = bool(cfg.get("smart_moe", False))
    try:
        am_kw = build_automap_kwargs(
            cfg,
            alloc=("fast" if is_sm else "sensitivity"),
            sensitivity_dir=Path(cfg["sensitivity_dir"]),
            per_expert=cfg.get("per_expert"),
            allow_lowbit=(True if pm_fmt == "2.0-dev" else bool(cfg.get("allow_lowbit", False))),
        )
        if pm_fmt != "1.0":
            am_kw["fmt"] = pm_fmt
        if is_sm:
            am_kw["smart_moe"] = True
        model_p = Path(cfg["model"])
        gen = automap.generate(model_p, **am_kw)
        if not is_sm and verify_lowbit_ctx is not None:
            gen = _run_verify_lowbit_for_plan_map(
                model_p=model_p, cfg=cfg, gen=gen, am_kw=am_kw, pm_fmt=pm_fmt,
                verify_lowbit_ctx=verify_lowbit_ctx, single_gpu_env=single_gpu_env,
                run_stage_fn=_run_stage_subprocess, spawn_stage_fn=_spawn_stage_subprocess,
                terminate_procs_fn=_terminate_procs, gpu_env_fn=_gpu_env,
            )
        s = gen["summary"]
        if pm_fmt == "1.0":
            enforce_lowbit_gate(
                bool(s.get("needs_lowbit")),
                int(s.get("lowbit_params", 0)),
                bool(cfg.get("allow_lowbit", False)),
                error_cls=automap.AutoMapError,
            )
        automap.write_width_map(gen["width_map"], Path(cfg["out_map"]))
        result_rec = {
            "head_width": str(s.get("head_width") or rules.HEAD_FAST_DEFAULT),
            "bits": (
                automap.nearest_valid_bits(s["target_bpw"])
                if pm_fmt == "1.0"
                else automap.nearest_valid_bits(s["target_bpw"], fmt=pm_fmt)
            ),
            "needs_lowbit": bool(s.get("needs_lowbit", False)),
            "per_expert": bool(s.get("per_expert", False)),
            "predicted_bpw": s["predicted_bpw"],
            "predicted_gb": s["predicted_gb"],
        }
        atomic_write_json(Path(cfg["out_result"]), result_rec, indent=2, sort_keys=True, trailing_newline=True)
        mec_s = f", max_expert_codes/layer={s['expert_codes_per_layer_max']}" if s.get("expert_codes_per_layer_max") is not None else ""
        print(
            f"[fitq quantize] sensitivity plan_map -> {cfg['out_map']} "
            f"(bpw={s['predicted_bpw']:.2f}, head={result_rec['head_width']}, per_expert={result_rec['per_expert']}{mec_s})",
            flush=True,
        )
        return 0
    except (automap.AutoMapError, ValueError, OSError) as e:
        print(f"fitq quantize: plan_map failed: {e}", file=sys.stderr)
        return 2


def _patch_convert_argv_from_plan_map(
    argv: list[str],
    result_path: Path,
    *,
    required: bool = False,
    effort_auto: bool = False,
    head_explicit: bool = False,
) -> list[str]:
    """Update ``convert`` stage ``--head`` / ``--bits`` / ``--allow-lowbit`` / ``--allow-split-groups`` from ``plan_map_result.json``."""
    if not result_path.is_file():
        if required:
            raise QuantizeError(
                f"plan_map stage completed but expected result file {result_path} is missing; "
                f"refusing to launch convert with unpatched arguments"
            )
        return list(argv)
    rec = json.loads(result_path.read_text(encoding="utf-8"))
    out = list(argv)
    head_w = rec.get("head_width")
    if head_w and not head_explicit:
        if "--head" in out:
            out[out.index("--head") + 1] = str(head_w)
        else:
            out += ["--head", str(head_w)]
    if rec.get("bits") is not None and "--bits" in out:
        out[out.index("--bits") + 1] = str(rec["bits"])
        if effort_auto:
            fmt_in_out = (
                out[out.index("--format") + 1]
                if ("--format" in out and out.index("--format") + 1 < len(out))
                else "1.0"
            )
            new_code = default_code(rec["bits"], snapshot=fmt_in_out)
            if "--effort" in out:
                e_idx = out.index("--effort")
                cur_eff = out[e_idx + 1]
                cur_ok = (cur_eff == "2x" and new_code in ASYM_MAX_EFFORT) or (
                    new_code is not None and effort_ok(new_code, cur_eff, snapshot=fmt_in_out)
                )
                if not cur_ok:
                    del out[e_idx : e_idx + 2]
            elif new_code is not None and (new_code in ASYM_MAX_EFFORT or effort_ok(new_code, "2x", snapshot=fmt_in_out)):
                out += ["--effort", "2x"]
    if rec.get("needs_lowbit") and "--allow-lowbit" not in out:
        out.append("--allow-lowbit")
    if rec.get("per_expert") and "--allow-split-groups" not in out:
        out.append("--allow-split-groups")
    return out


def _patch_hout_rows_from_ingest(stage: dict, text_dir: Path) -> dict:
    """If ingested text produced fewer base_rows than requested ``--calib-rows``, patch ``--rows`` & ``--row-range``."""
    _, actual_base = _peek_prebuilt_calib_rows(text_dir)
    if actual_base is None:
        return stage
    st = dict(stage)
    argv = list(stage["argv"])
    if "--rows" in argv:
        argv[argv.index("--rows") + 1] = str(actual_base)
    st["argv"] = argv
    if "multi_gpu" in stage and stage["multi_gpu"].get("mode") == "row_range_merge":
        mg = dict(stage["multi_gpu"])
        wpp = mg.get("wave_plan_params")
        if not isinstance(wpp, dict):
            raise QuantizeError("hout row_range_merge plan missing wave_plan_params")
        rebuilt = _build_hout_waves_plan(
            work_dir=Path(wpp["work_dir"]), hout_dir=Path(wpp["hout_dir"]),
            model_dir=Path(wpp["model_dir"]), effective_text_dir=Path(wpp["effective_text_dir"]),
            gpus=list(wpp.get("all_gpus") or []), stage_device=str(wpp["stage_device"]),
            threads=int(wpp["threads"]), hout_row_chunk=str(wpp["hout_row_chunk"]),
            hout_rows=actual_base, n_est_rows=actual_base, n_apps=int(wpp["n_apps"]),
            seq_len=int(wpp["seq_len"]), hidden_size=int(wpp["hidden_size"]),
            hc_mult=int(wpp["hc_mult"]), is_looped=bool(wpp["is_looped"]),
            model_settings=wpp.get("model_settings"), has_history=bool(wpp.get("has_history", False)),
            carry_mult=wpp.get("carry_mult"), segment=int(wpp.get("segment", 1)),
            offload_argv=list(wpp.get("offload_argv") or ()),
            width_map=wpp.get("width_map"), segment_arg=wpp.get("segment_arg"), keep_work=bool(wpp.get("keep_work", False)), per_layer_hout_bytes=wpp.get("per_layer_hout_bytes"))
        if rebuilt is None:
            st.pop("multi_gpu", None)
        else:
            old_ma = list(mg.get("merge_argv") or [])
            if "--merge" in old_ma:
                oend = old_ma.index("--merge") + 1
                while oend < len(old_ma) and not str(old_ma[oend]).startswith("-"):
                    oend += 1
                if oend < len(old_ma):
                    rebuilt["merge_argv"] = list(rebuilt["merge_argv"]) + old_ma[oend:]
            st["multi_gpu"] = rebuilt
    return st


def _run_parallel_shard_merge(stage: dict, *, extra_env: dict[str, str] | None = None, keep_work: bool = False,
                              deadline: float | None = None) -> int:
    """Run shard subprocesses in parallel (supporting sequential disk-bounded waves for ``hout``), then run merge."""
    return _orch_run_parallel_shard_merge(
        stage, extra_env=extra_env, keep_work=keep_work, error_cls=QuantizeError, deadline=deadline,
        run_stage_fn=_run_stage_subprocess, spawn_stage_fn=_spawn_stage_subprocess, terminate_procs_fn=_terminate_procs,
    )


def _hout_stage_with_segment(stage: dict, segment: str) -> dict:
    """The hout stage with ``--segment`` set to this run's --hout-segment, in its argv and every shard's (a saved
    hout plan from an earlier run keeps the old value otherwise). A hout that has already begun keeps the segment
    size it began with (its checkpoints are laid out per segment); delete its folder to restart it with another."""
    st = dict(stage, argv=_rewrite_flag(list(stage.get("argv") or ()), "--segment", segment))
    mg = st.get("multi_gpu")
    if isinstance(mg, dict) and mg.get("mode") == "row_range_merge":
        mg = dict(mg)
        waves = [[dict(sh, argv=_rewrite_flag(list(sh.get("argv") or ()), "--segment", segment)) for sh in ws]
                 for ws in (mg.get("waves") or [mg.get("shards") or []])]
        mg["waves"] = waves
        mg["shards"] = [sh for ws in waves for sh in ws]
        st["multi_gpu"] = mg
    return st


def _rewrite_flag(argv: list[str], flag: str, val: str) -> list[str]:
    """argv with ``flag val`` (replaced if present, else appended)."""
    av = list(argv)
    if flag in av and av.index(flag) + 1 < len(av):
        av[av.index(flag) + 1] = val
    else:
        av += [flag, val]
    return av


def _argv_with_budget(argv: list[str], flag: str, minutes: float) -> list[str]:
    """argv with `flag minutes` set (replaced if present): the time budget of --max-hours, given at run time only."""
    return _rewrite_flag(argv, flag, f"{max(minutes, 0.01):.2f}")


def _run_moe_lead_workers(
    stage: dict,
    plan_map_result_path: Path | None,
    *,
    init_timeout_s: float = 3600.0,
    extra_env: dict[str, str] | None = None,
    budget_min: float | None = None,
) -> int:
    """Run MoE lead (`--expert-workers --pipeline 2`) on gpus[0] + N-1 workers (`--worker`) on gpus[1:]."""
    mg, mod = stage["multi_gpu"], stage["module"]
    effort_auto = bool(stage.get("effort_auto", False))
    head_explicit = bool(stage.get("head_explicit", False))
    base_env = dict(extra_env) if extra_env else {}
    def _maybe_patch(av: list[str]) -> list[str]:
        av = (_patch_convert_argv_from_plan_map(av, plan_map_result_path, required=True, effort_auto=effort_auto, head_explicit=head_explicit)
              if plan_map_result_path is not None else list(av))
        return _argv_with_budget(av, "--budget-min", budget_min) if budget_min is not None else av
    lead_ready = Path(mg["work_dir"]) / "lead.ready"
    lead_proc = _spawn_stage_subprocess(mod, _maybe_patch(mg["lead"]["argv"]), extra_env={**base_env, **_gpu_env(mg["lead"]["gpu"])})
    worker_procs: list[subprocess.Popen] = []

    def _is_lead_ready() -> bool:
        try:
            return lead_ready.is_file() and int(json.loads(lead_ready.read_text(encoding="utf-8")).get("pid", -1)) == int(lead_proc.pid)
        except (OSError, ValueError, TypeError):
            return False

    try:
        t_start = time.monotonic()
        deadline, next_log = t_start + float(init_timeout_s), t_start + 60.0
        while not _is_lead_ready() and lead_proc.poll() is None and time.monotonic() < deadline:
            now = time.monotonic()
            if now >= next_log:
                print(f"[fitq quantize] waiting for convert lead startup (pid {lead_proc.pid}, {now - t_start:.0f}s elapsed; hashing checkpoint shards)...", flush=True)
                next_log = now + 60.0
            time.sleep(0.25)
        if lead_proc.poll() is not None:
            return int(lead_proc.returncode)
        if not _is_lead_ready():
            print(f"[fitq quantize] convert lead (pid {lead_proc.pid}) did not signal ready within {init_timeout_s:.0f}s; aborting", file=sys.stderr)
            _terminate_procs([lead_proc])
            return 1
        for wspec in mg["workers"]:
            worker_procs.append(_spawn_stage_subprocess(mod, _maybe_patch(wspec["argv"]), extra_env={**base_env, **_gpu_env(wspec["gpu"])}))
        while lead_proc.poll() is None:
            for wp in worker_procs:
                wrc = wp.poll()
                if wrc is not None and wrc not in (0, 3):
                    print(f"[fitq quantize] convert worker exited with code {wrc}; stopping lead & workers", file=sys.stderr)
                    _terminate_procs([lead_proc, *worker_procs])
                    return int(wrc)
            time.sleep(0.5)
        lead_rc = int(lead_proc.returncode)
        _terminate_procs(worker_procs)
        return lead_rc
    except BaseException:
        _terminate_procs([lead_proc, *worker_procs])
        raise


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if getattr(a, "trust_remote_code", False):
        os.environ["FITQ_TRUST_REMOTE_CODE"] = "1"
    try:
        plan, auto_map_doc = _build_plan_with_automap(a)
    except QuantizeError as e:
        print(f"fitq quantize: {e}", file=sys.stderr)
        return 2
    if a.dry_run:
        try:
            _check_out_overwrite_preflight(plan, plan_signature_fn=plan_signature)
        except RuntimeError as e:
            print(f"fitq quantize: preflight failed: {e}", file=sys.stderr)
            return 2
        print(json.dumps(plan, indent=2))
        return 0
    try:
        _preflight_checks(plan, a)
        state_path, state = _init_or_resume_state(plan)
    except QuantizeError as e:
        print(f"fitq quantize: {e}", file=sys.stderr)
        return 2
    from fitq.convert.runtime.ux import reap_stale_fitq_shm, shm_signal_guard
    reap_stale_fitq_shm()
    try:
        pf_fmt = str(plan.get("fitq_format") or DEFAULT_FORMAT)
        pf_info = (
            automap.inspect_model(Path(plan["model"]), model_settings=getattr(a, "model_settings", None))
            if pf_fmt == "1.0"
            else automap.inspect_model(Path(plan["model"]), model_settings=getattr(a, "model_settings", None), fmt=pf_fmt)
        )
    except Exception:
        pf_info = {}
    probe_info = probe_hardware(target_path=plan.get("out"))
    am_sum = plan.get("auto_width_map") or {}
    eta_info = estimate_convert_eta_seconds(
        kept_gpu_params=int(am_sum.get("kept_gpu_params") or plan.get("total_params") or 0),
        is_moe=bool(plan.get("moe")),
        n_experts=int(pf_info.get("n_experts") or am_sum.get("n_experts") or 0),
        fast_conversion=bool(plan.get("fast_conversion", False)),
        starts=plan.get("starts"),
        n_gpus=max(1, len(plan.get("gpus") or ())),
        probe_info=probe_info,
        fitq_fmt=str(plan.get("fitq_format") or DEFAULT_FORMAT),
    )
    calib_parts = [", ".join(a.text) if a.text else "Built-in 7-domain pack (offline)"]
    if getattr(a, "personalize", None):
        calib_parts.append(f"personalized: {a.personalize}")
    calib_desc = " + ".join(calib_parts)
    print(
        format_convert_preflight_card(plan, info=pf_info, probe_info=probe_info, eta_info=eta_info, calib_desc=calib_desc),
        flush=True,
    )
    if not confirm_long_run(eta_info["seconds"], yes=bool(getattr(a, "yes", False))):
        print("[fitq convert] cancelled by user.", file=sys.stderr)
        return 0
    work_dir, out_dir, gpus = Path(plan["work"]), Path(plan["out"]), list(plan.get("gpus") or [])
    has_plan_map = any(s["name"] == "plan_map" for s in plan["stages"])
    has_ingest = any(s["name"] == "ingest" for s in plan["stages"])
    if auto_map_doc is not None and "auto_width_map" in plan and not has_plan_map:
        automap.write_width_map(auto_map_doc, Path(plan["auto_width_map"]["path"]))

    stages, plan_map_result_path = plan["stages"], work_dir / "plan_map_result.json"
    ram_env = {"FITQ_MAX_HOST_RAM_BYTES": str(int(plan["max_host_ram_bytes"]))} if plan.get("max_host_ram_bytes") else {}
    single_gpu_env = {**ram_env, **(_gpu_env(gpus[0]) if gpus else {})}

    def _fail_stage(sn: str, msg: str) -> int:
        state["stages"][sn] = {"state": StageState.FAILED.value, "rc": 2}
        _write_pipeline_state(state_path, state)
        print(f"fitq quantize: {msg}", file=sys.stderr)
        return 2

    with shm_signal_guard():
        for idx, stage in enumerate(stages):
            sname = stage["name"]
            if ((state.get("stages") or {}).get(sname) or {}).get("state") == StageState.DONE.value:
                print(f"[fitq quantize] stage={sname} state=done (skipping)", flush=True)
                continue
            state.setdefault("stages", {})[sname] = {"state": StageState.RUNNING.value, "rc": None}
            _write_pipeline_state(state_path, state)
            print(f"[fitq quantize] stage={sname} module={stage['module']}", flush=True)

            if sname in ("ingest", "ingest_personal"):
                rc = _run_ingest_stage(stage)
            elif sname == "plan_map":
                sens_st = next((st_s for st_s in stages if st_s["name"] == "sensitivity"), None)
                vl_ctx = None
                if sens_st is not None and sens_st.get("module") == "fitq.budget.auto_sensitivity":
                    s_argv = sens_st.get("argv") or []
                    t_dir = s_argv[s_argv.index("--text") + 1] if "--text" in s_argv else str(work_dir / "calib")
                    s_dev = s_argv[s_argv.index("--device") + 1] if "--device" in s_argv else ("cuda:0" if gpus else a.device)
                    vl_ctx = {
                        "text_dir": t_dir,
                        "device": s_dev,
                        "gpus": list(gpus),
                        "ram_env": dict(ram_env),
                        "single_node": "--single-node" in s_argv,
                        "seed": (s_argv[s_argv.index("--seed") + 1] if "--seed" in s_argv else None),
                        "offload_argv": [
                            tok for flag in ("--offload-experts", "--offload-expert-chunk", "--expert-source")
                            if flag in s_argv for tok in (flag, s_argv[s_argv.index(flag) + 1])
                        ],
                    }
                rc = _run_plan_map_stage(stage, verify_lowbit_ctx=vl_ctx, single_gpu_env=single_gpu_env or None)
            elif sname in ("sensitivity", "sensitivity_personal", "route_stats") and "multi_gpu" in stage:
                rc = _run_parallel_shard_merge(stage, extra_env=ram_env or None)
            elif sname == "hout":
                saved_hout = state.get("hout_exec_plan")
                try:
                    if isinstance(saved_hout, dict) and saved_hout.get("name") == "hout":
                        eff_stage = saved_hout
                    else:
                        if stage.get("disk_error"):
                            raise QuantizeError(str(stage["disk_error"]))
                        eff_stage = _patch_hout_rows_from_ingest(stage, work_dir / "calib") if has_ingest else stage
                        state["hout_exec_plan"] = eff_stage
                        _write_pipeline_state(state_path, state)
                    if a.hout_segment is not None:
                        eff_stage = _hout_stage_with_segment(eff_stage, str(a.hout_segment))
                    if "multi_gpu" in eff_stage:
                        rc = _run_parallel_shard_merge(
                            eff_stage, extra_env={**ram_env, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
                            keep_work=bool(plan.get("keep_work", False)),
                        )
                    else:
                        rc = _run_stage_subprocess(eff_stage["module"], eff_stage["argv"],
                                                   extra_env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8", **single_gpu_env})
                except QuantizeError as e:
                    return _fail_stage(sname, str(e))
            elif sname == "convert":
                req_loop_b = int(stage.get("looped_scratch_bytes") or 0)
                if req_loop_b > 0:
                    c_argv_p = stage.get("argv") or []
                    conv_work_p = (Path(c_argv_p[c_argv_p.index("--work") + 1])
                                   if ("--work" in c_argv_p and c_argv_p.index("--work") + 1 < len(c_argv_p)) else work_dir)
                    if not (conv_work_p / "state.json").is_file():
                        free_b = _free_disk_bytes(conv_work_p)
                        if free_b is not None and req_loop_b > 0.95 * free_b:
                            return _fail_stage(
                                sname,
                                f"looped convert requires ~{req_loop_b / 1e9:.1f} GB scratch disk for work/loop + streams "
                                f"under {conv_work_p}, but only {free_b / 1e9:.1f} GB is free. "
                                f"Point --work to a larger filesystem or reduce --calib-rows.",
                            )
                try:
                    mg = stage.get("multi_gpu")
                    if mg and mg["mode"] in ("moe_lead_workers", "dense_lead_workers", "looped_moe_lead_workers"):
                        rc = _run_moe_lead_workers(
                            stage, plan_map_result_path if has_plan_map else None,
                            extra_env=ram_env or None,
                        )
                    else:
                        if mg:
                            kind_lbl = "looped model" if mg["mode"] == "looped_single_gpu" else "dense model"
                            print(f"[fitq quantize] {kind_lbl}: running convert on GPU {mg['gpus'][0]} "
                                  f"(H_out & sensitivity used all {len(mg['all_gpus'])} GPUs)", flush=True)
                        stage_argv = (
                            _patch_convert_argv_from_plan_map(
                                stage["argv"], plan_map_result_path, required=True,
                                effort_auto=bool(stage.get("effort_auto", False)),
                                head_explicit=bool(stage.get("head_explicit", False)),
                            )
                            if has_plan_map else stage["argv"]
                        )
                        env_c = ({**ram_env, **_gpu_env(mg["gpus"][0])} if mg else (dict(single_gpu_env) or None))
                        rc = _run_stage_subprocess(stage["module"], stage_argv, extra_env=env_c)
                except QuantizeError as e:
                    return _fail_stage(sname, str(e))
            elif sname in ("eval", "heal"):
                ev_env = ({**ram_env, **_gpu_env(",".join(gpus))} if len(gpus) > 1 else (dict(single_gpu_env) or None))
                rc = _run_stage_subprocess(stage["module"], stage["argv"], extra_env=ev_env)
            else:
                rc = _run_stage_subprocess(
                    stage["module"], stage["argv"],
                    extra_env=(dict(single_gpu_env) or None) if sname in ("sensitivity", "sensitivity_personal", "route_stats") else (ram_env or None),
                )

            if rc == 0:
                state["stages"][sname] = {"state": StageState.DONE.value, "rc": 0}
                if state_path.parent.exists() or idx + 1 < len(stages):
                    _write_pipeline_state(state_path, state)
            elif rc == 3:
                state["stages"][sname] = {"state": StageState.PAUSED.value, "rc": 3}
                _write_pipeline_state(state_path, state)
                print(f"[fitq quantize] stage {sname} paused (resumable, exit 3)", file=sys.stderr)
                return 3
            else:
                state["stages"][sname] = {"state": StageState.FAILED.value, "rc": int(rc)}
                _write_pipeline_state(state_path, state)
                print(f"[fitq quantize] stage {sname} exited with code {rc}", file=sys.stderr)
                return rc

    if not plan.get("keep_work", False) and work_dir.is_dir():
        protected_inputs: list[Path | str] = [plan["model"]]
        for raw_t in (a.text or ()):
            for _cat, src in text_ingest.parse_text_specs(raw_t):
                if not text_ingest.is_hf_dataset_spec(src):
                    protected_inputs.append(src)
        protected_inputs.extend(p for p in (a.hout, a.sensitivity, a.width_map, getattr(a, "personalize", None)) if p)
        if a.coverage and a.coverage not in ("none", "auto") and Path(a.coverage).exists():
            protected_inputs.append(a.coverage)
        if a.model_settings and Path(a.model_settings).exists():
            protected_inputs.append(a.model_settings)
        if _is_safe_work_dir_to_delete(work_dir, out_dir, protected_paths=protected_inputs):
            shutil.rmtree(work_dir)
            print(f"[fitq quantize] cleaned up verified work dir {work_dir} (pass --keep-work to retain)", flush=True)
        else:
            print(f"[fitq quantize] warning: skipping work dir cleanup because --out or an input path overlaps or lies inside --work ({work_dir})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
