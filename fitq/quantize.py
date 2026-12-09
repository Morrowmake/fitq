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
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.format.codes import ASYM_MAX_EFFORT, LOWBIT_GATE_WEIGHTS, default_code, effort_ok, parse_bits
from fitq.plan import PlanError, add_targeting_arguments, parse_targeting_options, resolve_model_dir
from fitq.text import ingest as text_ingest

DEFAULT_CALIB_TEXT = text_ingest.FALLBACK_HF_CALIB
DEFAULT_DENSE_CALIB_ROWS = 128
DEFAULT_DENSE_MAX_CALIB_ROWS = 256
DEFAULT_MOE_BASE_CALIB_ROWS = 128
MAX_AUTO_MOE_COVERAGE_ROWS = 2048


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


class MergeMode(str, Enum):
    """Explicit merge strategy for multi-GPU sharded stages (hout / sensitivity)."""
    BATCH = "batch"
    FOLLOW_CONSUME = "follow_consume"


class QuantizeError(ValueError):
    """Hard refusal for invalid ``fitq quantize`` inputs or configuration."""


def _detect_visible_gpus() -> list[str]:
    """Detect visible CUDA GPU IDs WITHOUT initializing CUDA in the parent process."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        raw = [tok.strip() for tok in cvd.split(",") if tok.strip()]
        if not raw:
            return []
        return raw
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode == 0:
            found = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
            if found:
                return found
    except OSError:
        pass
    return []


def parse_gpus(spec: str | None) -> list[str]:
    """Parse ``--gpus`` spec (``0,1,2,3`` or ``auto``) into a deduplicated list of physical/visible GPU IDs.

    When ``CUDA_VISIBLE_DEVICES`` is set in the environment (e.g. under a GPU scheduler or container
    resource limit), user-provided indices are interpreted as logical indices ``0 <= i < len(visible)``
    and mapped strictly to ``visible[i]`` so child subprocesses can NEVER escape the process's allocated
    GPUs. Out-of-range indices or an empty ``CUDA_VISIBLE_DEVICES`` are hard-refused.
    """
    if spec is None:
        return []
    s = str(spec).strip()
    if not s:
        return []

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        visible = list(dict.fromkeys(t.strip() for t in cvd.split(",") if t.strip()))
        if not visible:
            raise QuantizeError(
                f"--gpus {spec!r}: CUDA_VISIBLE_DEVICES is empty (no GPUs allocated to this process)"
            )
        if s.lower() == "auto":
            return list(visible)
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if not parts:
            raise QuantizeError(f"--gpus {spec!r}: expected 'auto' or comma-separated non-negative GPU IDs (e.g. 0,1)")
        out: list[str] = []
        seen_logical: set[str] = set()
        seen_mapped: set[str] = set()
        for tok in parts:
            if not tok.isdigit():
                raise QuantizeError(f"--gpus {spec!r}: invalid GPU ID {tok!r} (expected non-negative integer)")
            if tok in seen_logical:
                raise QuantizeError(f"--gpus {spec!r}: duplicate GPU ID {tok!r}")
            idx = int(tok)
            if idx < 0 or idx >= len(visible):
                raise QuantizeError(
                    f"--gpus {spec!r}: logical GPU index {idx} is out of range for "
                    f"CUDA_VISIBLE_DEVICES={cvd!r} (valid logical indices: 0..{len(visible) - 1})"
                )
            mapped = visible[idx]
            if mapped in seen_mapped:
                raise QuantizeError(f"--gpus {spec!r}: duplicate mapped GPU {mapped!r}")
            seen_logical.add(tok)
            seen_mapped.add(mapped)
            out.append(mapped)
        return out

    if s.lower() == "auto":
        gpus = _detect_visible_gpus()
        if not gpus:
            raise QuantizeError("--gpus auto: no CUDA GPUs detected (pass explicit GPU IDs like --gpus 0,1 or omit --gpus)")
        return gpus
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise QuantizeError(f"--gpus {spec!r}: expected 'auto' or comma-separated non-negative GPU IDs (e.g. 0,1)")
    out = []
    seen: set[str] = set()
    for tok in parts:
        if not tok.isdigit():
            raise QuantizeError(f"--gpus {spec!r}: invalid GPU ID {tok!r} (expected non-negative integer)")
        if tok in seen:
            raise QuantizeError(f"--gpus {spec!r}: duplicate GPU ID {tok!r}")
        seen.add(tok)
        out.append(tok)
    return out


def compute_row_ranges(total_rows: int, n_shards: int) -> list[tuple[int, int]]:
    """Evenly partition ``total_rows`` into up to ``n_shards`` contiguous half-open ``[r0, r1)`` slices."""
    n = max(1, int(total_rows))
    k = max(1, min(int(n_shards), n))
    return [(i * n // k, (i + 1) * n // k) for i in range(k)]


def _subprocess_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build a clean child-process environment preserving repo PYTHONPATH and merging ``extra_env``."""
    env = dict(os.environ)
    pp = [str(_PKG_ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(_PKG_ROOT)]
    env["PYTHONPATH"] = os.pathsep.join(pp)
    if extra_env:
        env.update(extra_env)
    return env


def _run_stage_subprocess(modname: str, argv: list[str], *, extra_env: dict[str, str] | None = None) -> int:
    """Execute a pipeline stage module in a clean subprocess (prevents CUDA init contamination across stages)."""
    cmd = [sys.executable, "-m", modname, *argv]
    return int(subprocess.run(cmd, env=_subprocess_env(extra_env)).returncode)


def _spawn_stage_subprocess(modname: str, argv: list[str], *, extra_env: dict[str, str] | None = None) -> subprocess.Popen:
    """Spawn a background child subprocess in its own process group for clean teardown of child worker pools."""
    cmd = [sys.executable, "-m", modname, *argv]
    kw = {"start_new_session": True} if os.name == "posix" else {}
    return subprocess.Popen(cmd, env=_subprocess_env(extra_env), **kw)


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
    """Strip ephemeral execution knobs (--row-chunk, --mem-divisor, --offload-experts*, disk/cleanup flags) from plan_signature."""
    ephemeral_offload = ("--offload-experts", "--offload-expert-chunk")
    name = stage.get("name")
    if name == "hout":
        return {
            "name": "hout",
            "module": stage.get("module"),
            "argv": _strip_argv_flags(list(stage.get("argv") or ()), ("--row-chunk", "--mem-divisor", *ephemeral_offload)),
        }
    bool_strip = _CONVERT_SIGNATURE_STRIP_FLAGS if name == "convert" else ()
    out = {
        "name": name,
        "module": stage.get("module"),
        "argv": _strip_argv_flags(list(stage.get("argv") or ()), ephemeral_offload, bool_strip),
    }
    if "multi_gpu" in stage:
        mg = dict(stage["multi_gpu"])
        if isinstance(mg.get("lead"), dict) and "argv" in mg["lead"]:
            mg["lead"] = {**mg["lead"], "argv": _strip_argv_flags(list(mg["lead"]["argv"]), ephemeral_offload, bool_strip)}
        if isinstance(mg.get("workers"), list):
            mg["workers"] = [
                {**w, "argv": _strip_argv_flags(list(w["argv"]), ephemeral_offload, bool_strip)}
                if isinstance(w, dict) and "argv" in w else w
                for w in mg["workers"]
            ]
        if isinstance(mg.get("clean_argv"), list):
            mg["clean_argv"] = _strip_argv_flags(list(mg["clean_argv"]), ephemeral_offload, bool_strip)
        if isinstance(mg.get("shards"), list):
            mg["shards"] = [
                {**sh, "argv": _strip_argv_flags(list(sh["argv"]), ephemeral_offload, bool_strip)}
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
        "prefer_speed": plan.get("prefer_speed"),
        "vision": plan.get("vision"),
        "mtp": plan.get("mtp"),
        **({"embedding": plan.get("embedding")} if plan.get("embedding", "int8row") != "int8row" else {}),
        "tp_safe": plan.get("tp_safe"),
        "gpus": plan.get("gpus") or [],
        "sizing": plan.get("sizing"),
        "fitq_format": plan.get("fitq_format"),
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
        "stages": {s["name"]: {"state": StageState.PENDING.value, "rc": None} for s in plan["stages"]},
    }
    _write_pipeline_state(state_path, state)
    return state_path, state


def _validate_text_inputs(text_specs: list[str] | None, domain_weights: str | None) -> tuple[list[tuple[str | None, str]], bool, bool, bool]:
    """Validate ``--text`` specs and return ``(parsed_specs, is_prebuilt_dir, used_default, used_bundled_default)``."""
    used_default = not text_specs
    used_bundled = False
    if used_default:
        def_spec, used_bundled = _resolve_default_calib()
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

    # Validate local paths exist (never mistake missing local .jsonl/.txt paths for HuggingFace datasets!)
    for _cat, src in parsed:
        p = Path(src)
        if not p.exists() and not text_ingest.is_hf_dataset_spec(src):
            raise QuantizeError(f"--text {src}: file or directory not found")
    return parsed, False, used_default, used_bundled


def _peek_prebuilt_calib_meta(text_dir: Path) -> tuple[int | None, int | None, int | None]:
    """Return ``(rows, base_rows, seq_len)`` from a prebuilt calibration directory's ``manifest.json`` (or ``tokens.pt``)."""
    rows: int | None = None
    base_rows: int | None = None
    seq_len: int | None = None
    mp = text_dir / "manifest.json"
    if mp.is_file():
        try:
            man = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            man = None
        if isinstance(man, dict):
            frec = (man.get("files") or {}).get("tokens.pt") or {}
            r = man.get("rows") if man.get("rows") is not None else frec.get("rows")
            b = man.get("base_rows")
            sl = man.get("seq_len") if man.get("seq_len") is not None else frec.get("seq_len")
            if isinstance(r, int) and r > 0:
                rows = int(r)
            if isinstance(b, int) and b > 0:
                base_rows = int(b)
            if isinstance(sl, int) and sl > 0:
                seq_len = int(sl)
    # P2-3: If manifest.json omitted rows/seq_len, inspect tokens.pt shape directly instead of guessing 128.
    if rows is None or seq_len is None:
        tp = text_dir / "tokens.pt"
        if tp.is_file():
            try:
                import torch
                obj = torch.load(tp, map_location="cpu", weights_only=True)
                if isinstance(obj, torch.Tensor) and obj.ndim >= 1 and int(obj.shape[0]) > 0:
                    if rows is None:
                        rows = int(obj.shape[0])
                    if seq_len is None and obj.ndim >= 2 and int(obj.shape[1]) > 0:
                        seq_len = int(obj.shape[1])
            except Exception:
                pass
    return rows, base_rows, seq_len


def _peek_prebuilt_calib_rows(text_dir: Path) -> tuple[int | None, int | None]:
    """Return ``(rows, base_rows)`` from a prebuilt calibration directory's ``manifest.json`` (or ``tokens.pt``)."""
    rows, base_rows, _ = _peek_prebuilt_calib_meta(text_dir)
    return rows, base_rows


def _free_disk_bytes(path: Path) -> int | None:
    """Return free bytes on the filesystem backing ``path`` (walking up to the nearest existing parent)."""
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return int(shutil.disk_usage(probe).free)
    except OSError:
        return None


def _query_nvidia_smi_gpus() -> dict[str, tuple[int, tuple[int, int]]]:
    """Query physical GPU ``{index_str: (free_bytes, (cc_major, cc_minor))}`` via ``nvidia-smi`` without initializing CUDA."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode != 0:
            return {}
        out: dict[str, tuple[int, tuple[int, int]]] = {}
        for ln in r.stdout.splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) < 3:
                continue
            idx_s = parts[0]
            try:
                free_mib = int(float(parts[1]))
                cc_parts = parts[2].split(".")
                cc = (int(cc_parts[0]), int(cc_parts[1]) if len(cc_parts) > 1 else 0)
            except ValueError:
                continue
            out[idx_s] = (free_mib * (1 << 20), cc)
        return out
    except OSError:
        return {}


def _preflight_checks(plan: dict, a: argparse.Namespace) -> None:
    """Fast upfront checks before multi-hour sensitivity/H_out stages (zero CUDA init in parent)."""
    from fitq.format import header as hx_header

    model_dir = Path(plan["model"])
    try:
        hx_header.source_files_meta(model_dir)
    except hx_header.HxFormatError as e:
        raise QuantizeError(f"preflight failed: {e}") from None

    stage_dev = str(getattr(a, "device", "cuda") or "cuda").strip().lower()
    needs_cuda = (bool(plan.get("gpus")) or stage_dev != "cpu") and any(
        s["name"] in ("convert", "hout", "sensitivity") for s in (plan.get("stages") or [])
    )
    if not needs_cuda:
        return

    gpus = [str(g) for g in (plan.get("gpus") or [])]
    if not gpus:
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cvd is not None:
            gpus = [t.strip() for t in cvd.split(",") if t.strip()]
    smi = _query_nvidia_smi_gpus()
    if smi:
        selected = [g for g in gpus if g in smi] if gpus else sorted(smi.keys(), key=lambda x: int(x) if x.isdigit() else 0)
        for gid in selected:
            _, (maj, minr) = smi[gid]
            if maj < 8:
                raise QuantizeError(
                    f"preflight failed: GPU {gid} has compute capability sm_{maj}{minr}; "
                    f"FITQ CUDA trellis encoders require NVIDIA Ampere or newer (sm_80+)"
                )

    from fitq.convert.runtime import build as cuda_build
    ch = cuda_build.cuda_home()
    nvcc = (Path(ch) / "bin" / "nvcc") if ch else None
    if not (nvcc and nvcc.is_file()) and shutil.which("nvcc") is None:
        raise QuantizeError(
            "preflight failed: CUDA compiler 'nvcc' not found (install the CUDA toolkit or set CUDA_HOME "
            "so FITQ CUDA trellis extensions can compile)"
        )


def _estimate_hout_segment(
    *,
    n_layers: int,
    hidden_size: int,
    total_params: int = 0,
    is_looped: bool = False,
    has_history: bool = False,
    gpus: list[str] | None = None,
    stage_device: str = "auto",
    free_vram_bytes_override: int | None = None,
) -> int:
    """Estimate the segment length ``hout --segment auto`` selects (mirrors ``hout.py:segment_plan``).

    Queries free GPU VRAM via ``nvidia-smi`` (never initializes CUDA in the parent process and matches exact
    physical GPU IDs even when ``CUDA_VISIBLE_DEVICES`` remaps logical indices).
    """
    n_l = max(1, int(n_layers))
    if is_looped or has_history:
        return 1
    free_vram = free_vram_bytes_override
    if free_vram is None:
        want_cuda = bool(gpus) or str(stage_device).startswith("cuda") or str(stage_device) == "auto"
        if want_cuda:
            smi = _query_nvidia_smi_gpus()
            if smi:
                sel: list[str] = [str(g) for g in (gpus or ()) if str(g) in smi]
                if not sel:
                    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
                    if cvd is not None:
                        sel = [t.strip() for t in cvd.split(",") if t.strip() in smi]
                if not sel:
                    first = sorted(smi.keys(), key=lambda x: int(x) if x.isdigit() else 0)[0]
                    sel = [first]
                free_vram = min(smi[gid][0] for gid in sel)
    if free_vram is None or free_vram <= 0:
        return 1
    if total_params > 0:
        layer_bytes = max(1, (int(total_params) * 2) // n_l)
    else:
        d_i = max(1, int(hidden_size))
        layer_bytes = max(1, d_i * d_i * 12 * 2)
    per_layer_est = max(1, int(layer_bytes * 2.5))
    usable = int(free_vram * 0.70)
    return max(1, min(n_l, usable // per_layer_est))


def _hout_scratch_per_row_bytes(
    *,
    n_apps: int,
    seq_len: int,
    hidden_size: int,
    hc_mult: int = 1,
    is_looped: bool = False,
    has_history: bool = False,
    carry_mult: int | None = None,
    segment: int = 1,
) -> int:
    """Transient disk scratch bytes per row for ``hout --row-chunk off`` (with 1.25x safety margin).

    On history-carried models (looped or unlooped AttnRes): ``(n_apps * D + 2 * W + D) * seq_len * 2``
    where ``W = D * carry_mult`` (accounts for ``x0..xA`` compact history files of width ``D`` plus
    ``g0, g1`` carried gradient files of width ``W``).
    On other non-looped models with ``--segment S``: ``(ceil(n_apps / S) + 3) * (D * hc_mult) * seq_len * 2``
    (only segment boundary hidden-state files ``x0, xS, ..., xA`` plus ``g0, g1`` are stored on disk).
    """
    d_i = max(1, int(hidden_size))
    s_i = max(1, int(seq_len))
    a_i = max(1, int(n_apps))
    if is_looped or has_history:
        cm = max(1, int(carry_mult)) if carry_mult is not None else max(int(hc_mult), 9)
        w_i = d_i * cm
        raw = (a_i * d_i + 2 * w_i + d_i) * s_i * 2
    else:
        seg = max(1, int(segment))
        eff_hidden = d_i * max(1, int(hc_mult))
        n_files = math.ceil(a_i / seg) + 3
        raw = n_files * s_i * eff_hidden * 2
    return max(1, int(math.ceil(raw * 1.25)))


def _select_hout_row_chunk(
    work_dir: Path,
    *,
    n_layers: int,
    hidden_size: int,
    n_rows: int,
    seq_len: int,
    is_looped: bool,
    has_history: bool = False,
    hc_mult: int = 1,
    carry_mult: int | None = None,
    n_apps: int | None = None,
    segment: int = 1,
) -> str:
    """R6 + P1-2: Prefer ``--row-chunk off`` (enabling ``--segment auto``) when disk space suffices for one-pass H_out work files."""
    if is_looped:
        return "off"
    eff_apps = max(int(n_layers), int(n_apps)) if n_apps is not None else int(n_layers)
    if has_history:
        cm = max(1, int(carry_mult)) if carry_mult is not None else max(int(hc_mult), 9)
        est_bytes = max(1, (eff_apps * int(hidden_size) + 2 * int(hidden_size) * cm + int(hidden_size)) * int(n_rows) * int(seq_len) * 2)
    else:
        seg = max(1, int(segment))
        eff_hidden = int(hidden_size) * max(1, int(hc_mult))
        n_files = math.ceil(eff_apps / seg) + 3
        est_bytes = max(1, n_files * int(n_rows) * int(seq_len) * eff_hidden * 2)
    free_bytes = _free_disk_bytes(work_dir)
    if free_bytes is None:
        return "off"
    return "off" if free_bytes >= 2 * est_bytes else "auto"


def _build_hout_waves_plan(
    *,
    work_dir: Path,
    hout_dir: Path,
    model_dir: Path,
    effective_text_dir: Path,
    gpus: list[str],
    stage_device: str,
    threads: int,
    hout_row_chunk: str,
    hout_rows: int | None,
    n_est_rows: int,
    n_apps: int,
    seq_len: int,
    hidden_size: int,
    hc_mult: int,
    is_looped: bool,
    model_settings: str | None,
    has_history: bool = False,
    carry_mult: int | None = None,
    segment: int = 1,
    width_map: str | None = None,
    free_bytes_override: int | None = None,
    defer_disk_error: bool = False,
    offload_argv: list[str] | None = None,
) -> dict | None:
    """Build disk-bounded sequential multi-wave ``hout`` plan (Live Bug #2).

    Whenever ``hout_row_chunk == 'off'`` (always on looped models, or non-looped ``--row-chunk off``)
    and ``total_scratch > 0.55 * free_disk``, partitions ``n_est_rows`` into sequential waves of
    parallel shards (each wave bounded to ``<= 0.50 * free_disk``) so transient ``work/`` files are
    deleted between waves before a single final ``--merge`` over all shard outputs!
    Returns ``None`` when 1 wave x <=1 GPU suffices (single-process ``hout``).
    """
    n_rows_i = max(1, int(n_est_rows))
    n_waves = 1
    wave_spans: list[tuple[int, int]] = [(0, n_rows_i)]
    deferred_err: str | None = None

    if hout_row_chunk == "off":
        per_row_b = _hout_scratch_per_row_bytes(
            n_apps=n_apps, seq_len=seq_len, hidden_size=hidden_size,
            hc_mult=hc_mult, is_looped=is_looped, has_history=has_history,
            carry_mult=carry_mult, segment=segment,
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
            else:
                total_b = per_row_b * n_rows_i
                if total_b > int(0.55 * free_b):
                    max_wave_rows = max(1, int(0.50 * free_b) // per_row_b)
                    n_waves = max(1, int(math.ceil(n_rows_i / float(max_wave_rows))))
                    wave_spans = compute_row_ranges(n_rows_i, n_waves)

    if deferred_err is not None:
        return {"mode": "deferred_disk_error", "error": deferred_err}

    if n_waves == 1 and len(gpus) <= 1:
        return None

    n_parallel = max(1, len(gpus))
    waves: list[list[dict]] = []
    flat_shards: list[dict] = []
    shard_dirs: list[str] = []
    used_gpus_set: list[str] = []
    global_idx = 0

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
            s_argv = [
                "--model", str(model_dir),
                "--text", str(effective_text_dir),
                "--out", str(sdir),
                "--device", "cuda:0" if gid is not None else stage_device,
                "--threads", str(threads),
                "--experts", "off",
                "--sums", "split",
                "--row-chunk", hout_row_chunk,
                "--segment", "auto",
                "--max-minutes", "0",
                "--row-range", f"{r0}:{r1}",
            ]
            if hout_row_chunk == "auto":
                s_argv += ["--mem-divisor", str(len(sub_spans))]
            if hout_rows is not None:
                s_argv += ["--rows", str(hout_rows)]
            if model_settings:
                s_argv += ["--model-settings", model_settings]
            if offload_argv:
                s_argv += list(offload_argv)
            if width_map:
                s_argv += ["--width-map", str(width_map)]
            sh_spec: dict = {
                "gpu": gid,
                "row_range": f"{r0}:{r1}",
                "out": str(sdir),
                "wave": w_idx,
                "argv": s_argv,
            }
            wave_shards.append(sh_spec)
            flat_shards.append(sh_spec)
        waves.append(wave_shards)

    merge_argv = [
        "--model", str(model_dir),
        "--text", str(effective_text_dir),
        "--out", str(hout_dir),
        "--threads", str(threads),
    ]
    if hout_rows is not None:
        merge_argv += ["--rows", str(hout_rows)]
    if model_settings:
        merge_argv += ["--model-settings", model_settings]
    merge_argv += ["--merge", *shard_dirs]

    return {
        "mode": "row_range_merge",
        "gpus": used_gpus_set,
        "n_waves": len(waves),
        "waves": waves,
        "shards": flat_shards,
        "merge_argv": merge_argv,
        "wave_plan_params": {
            "work_dir": str(work_dir),
            "hout_dir": str(hout_dir),
            "model_dir": str(model_dir),
            "effective_text_dir": str(effective_text_dir),
            "all_gpus": list(gpus),
            "stage_device": stage_device,
            "threads": int(threads),
            "hout_row_chunk": hout_row_chunk,
            "n_apps": int(n_apps),
            "seq_len": int(seq_len),
            "hidden_size": int(hidden_size),
            "hc_mult": int(hc_mult),
            "has_history": bool(has_history),
            "carry_mult": carry_mult,
            "segment": int(max(1, segment)),
            "is_looped": bool(is_looped),
            "model_settings": model_settings,
            "offload_argv": list(offload_argv or ()),
            "width_map": width_map,
        },
    }


def _compute_moe_tap_chunk(n_experts: int, n_gpus: int) -> int:
    """R8: Optimal multi-GPU MoE ``--tap-chunk`` (multiple of 16, bounded to [16, 64])."""
    return max(16, min(64, ((int(n_experts) // max(1, 2 * int(n_gpus))) // 16) * 16))


def _compute_calib_bs(
    seq_len: int,
    *,
    n_layers: int = 0,
    total_params: int = 0,
    gpus: list[str] | None = None,
    stage_device: str = "auto",
) -> int:
    """R9: Token-budget-safe ``--calib-bs`` (also bounded on <=20 GiB GPUs for >5 GB/layer MoE checkpoints)."""
    bs = min(8, max(1, 32768 // max(1, int(seq_len))))
    if bs > 4 and n_layers > 0 and total_params > 0:
        layer_bytes = (int(total_params) * 2) // int(n_layers)
        if layer_bytes > (5 << 30):
            want_cuda = bool(gpus) or str(stage_device).startswith("cuda") or str(stage_device) == "auto"
            if want_cuda:
                smi = _query_nvidia_smi_gpus()
                if smi:
                    sel = [str(g) for g in (gpus or ()) if str(g) in smi]
                    if not sel:
                        cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
                        if cvd is not None:
                            sel = [t.strip() for t in cvd.split(",") if t.strip() in smi]
                    if not sel:
                        sel = [sorted(smi.keys(), key=lambda x: int(x) if x.isdigit() else 0)[0]]
                    min_free = min(smi[gid][0] for gid in sel)
                    if min_free < (20 << 30):
                        bs = 4
    return bs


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

    gpus = parse_gpus(getattr(a, "gpus", None))
    stage_device = "cuda:0" if gpus else a.device

    try:
        opts = parse_targeting_options(a)
    except PlanError as e:
        raise QuantizeError(str(e)) from None

    # Validate mutual exclusion of sizing flags
    sizing_flags = [k for k in ("vram_gib", "target_gb", "bpw", "bits") if opts[k] is not None]
    if len(sizing_flags) > 1:
        raise QuantizeError("give at most one of --vram, --target-gb, --bpw, or --bits")
    if a.width_map is not None and any(opts[k] is not None for k in ("vram_gib", "target_gb", "bpw")):
        raise QuantizeError("--width-map cannot be combined with --vram, --target-gb, or --bpw")
    if opts["vram_gib"] is not None and not opts["context_explicit"]:
        raise QuantizeError(
            "--vram requires an explicit --context (e.g. --context 32k or --context 128k) so the converter knows "
            "how much GPU memory to leave for KV cache; run 'fitq plan --model ... --vram ...' to preview context options"
        )
    if opts["context_explicit"] and opts["vram_gib"] is None:
        raise QuantizeError(
            "--context only affects sizing when paired with --vram "
            "(use 'fitq plan --target-gb ... --context ...' to preview VRAM usage without changing model size)"
        )

    # Refuse --sensitivity DIR with fixed --bits or --width-map (--quality max resolves cleanly to
    # fixed-width two-sided + 2x effort without sensitivity, matching --help).
    if opts["sensitivity"] is not None and (opts["bits"] is not None or a.width_map is not None):
        raise QuantizeError(
            "--sensitivity DIR runs sensitivity-guided mixed-width allocation and cannot be combined with fixed "
            "--bits or --width-map (target --vram / --target-gb / --bpw instead)"
        )
    if a.calib_rows is not None and int(a.calib_rows) < 1:
        raise QuantizeError(f"--calib-rows must be >= 1, got {a.calib_rows}")
    if getattr(a, "coverage_rows", None) is not None and int(a.coverage_rows) < 0:
        raise QuantizeError(f"--coverage-rows must be >= 0, got {a.coverage_rows}")
    if int(a.seq_len) < 16:
        raise QuantizeError(f"--seq-len must be >= 16, got {a.seq_len}")
    if int(a.threads) < 1:
        raise QuantizeError(f"--threads must be >= 1, got {a.threads}")
    if getattr(a, "low_disk", False) and a.keep_work:
        raise QuantizeError(
            "--low-disk and --keep-work are mutually exclusive: --low-disk deletes layer checkpoints during final assembly"
        )
    offload_mode = str(getattr(a, "offload_experts", "auto") or "auto")
    offload_chunk = getattr(a, "offload_expert_chunk", None)
    if offload_chunk is not None and int(offload_chunk) < 1:
        raise QuantizeError(f"--offload-expert-chunk must be >= 1, got {offload_chunk}")
    offload_argv: list[str] = []
    if offload_mode != "auto":
        offload_argv += ["--offload-experts", offload_mode]
    if offload_chunk is not None:
        offload_argv += ["--offload-expert-chunk", str(int(offload_chunk))]

    parsed_text, text_is_prebuilt, used_default_text, used_bundled_default = _validate_text_inputs(a.text, a.domain_weights)
    if used_default_text:
        if used_bundled_default:
            print(
                "[fitq quantize] no --text supplied; using bundled 6-domain default calibration corpus "
                "(code/tools/math/multilingual/chat/structured; pass --text for custom data)",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"[fitq quantize] no --text supplied; using default public calibration dataset "
                f"{DEFAULT_CALIB_TEXT} (pass --text with domain-matched data for best quality)",
                file=sys.stderr,
                flush=True,
            )

    # E1: legacy-tail coverage is deleted!
    if a.coverage == "legacy-tail":
        raise QuantizeError("--coverage legacy-tail has been removed; omit --coverage for automatic MoE coverage or pass --coverage DIR | none")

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
        info = automap.inspect_model(model_dir, model_settings=opts["model_settings"])
    except automap.AutoMapError as e:
        raise QuantizeError(str(e)) from None

    total_params = info["total_params"]
    is_moe = bool(info["is_moe"] or st.moe)
    lp_info = info.get("loop_passes")
    is_looped = (
        any(int(v) > 1 for v in lp_info.values())
        if isinstance(lp_info, dict)
        else bool(lp_info)
    )

    # C2: enforce MoE-only --prefer-speed up-front (even under --bits / --width-map)
    if opts["prefer_speed"] and not is_moe:
        raise QuantizeError(
            "--prefer-speed is only supported on MoE models (on dense models every weight is read on every token, "
            "so active bytes read per token are fixed by the target size)"
        )

    quality = opts["quality"]
    runs_auto_sensitivity = (
        quality == "max" and opts["sensitivity"] is None and a.width_map is None and opts["bits"] is None
    )

    per_expert_opt = getattr(a, "per_expert", None)
    if per_expert_opt is True and not is_moe:
        raise QuantizeError("--per-expert is only supported on MoE models")
    if per_expert_opt is True and opts["sensitivity"] is None and not runs_auto_sensitivity:
        raise QuantizeError(
            "--per-expert requires per-domain routing counts from sensitivity "
            "(use --quality max, or pass --sensitivity DIR containing route_counts)"
        )

    # Auto mixed-width allocation when --vram, --target-gb, --bpw, or --sensitivity DIR is requested without --width-map
    auto_map_doc: dict | None = None
    auto_map_summary: dict | None = None
    effective_width_map: str | None = a.width_map
    needs_automap = (a.width_map is None) and (
        any(opts[k] is not None for k in ("vram_gib", "target_gb", "bpw"))
        or opts["sensitivity"] is not None
    )

    if needs_automap:
        eff_bpw = (
            4.0
            if (opts["bpw"] is None and opts["target_gb"] is None and opts["vram_gib"] is None)
            else opts["bpw"]
        )
        try:
            gen = automap.generate(
                model_dir,
                bpw=eff_bpw,
                target_gb=opts["target_gb"],
                vram_gib=opts["vram_gib"],
                cards=opts["cards"],
                context_tokens=opts["context_tokens"],
                users=opts["users"],
                kv_dtype=opts["kv_dtype"],
                reserve_gib=opts["reserve_gib"],
                drafter=opts["drafter"],
                include_vision_vram=opts["include_vision_vram"],
                vision=opts["vision"],
                mtp=opts["mtp"],
                embedding=opts["embedding"],
                prefer_speed=opts["prefer_speed"],
                tp_safe=opts["tp_safe"],
                alloc=opts["alloc"],
                sensitivity_dir=opts["sensitivity"],
                model_settings=opts["model_settings"],
                quality=opts["quality"],
                per_expert=per_expert_opt if (opts["sensitivity"] is not None or per_expert_opt is False) else None,
                allow_lowbit=bool(a.allow_lowbit),
            )
        except (automap.AutoMapError, ValueError) as e:
            raise QuantizeError(str(e)) from None
        auto_map_doc = gen["width_map"]
        auto_map_path = work_dir / "auto_width_map.json"
        auto_map_summary = {**gen["summary"], "path": str(auto_map_path)}
        effective_width_map = str(auto_map_path)
        resolved_bits = automap.nearest_valid_bits(auto_map_summary["target_bpw"])
        sizing = {
            "mode": "auto_vram" if opts["vram_gib"] is not None else ("auto_target_gb" if opts["target_gb"] is not None else "auto_bpw"),
            "bits": resolved_bits,
            "target_bpw": auto_map_summary["target_bpw"],
            "predicted_bpw": auto_map_summary["predicted_bpw"],
            "predicted_gb": auto_map_summary["predicted_gb"],
            "text_gpu_vram_gib": auto_map_summary["text_gpu_vram_gib"],
            "auto_width_map": str(auto_map_path),
        }
    elif opts["bits"] is not None:
        norm = parse_bits(opts["bits"])
        sizing = {"mode": "uniform_bits", "bits": norm, "target_bpw": float(norm)}
    else:
        sizing = {"mode": "width_map" if a.width_map else "default", "bits": 4, "target_bpw": 4.0}

    # Up-front lowbit safety gate (> 1B params below 3-bit)
    needs_lowbit = False
    lowbit_params = 0
    if auto_map_summary is not None:
        needs_lowbit = bool(auto_map_summary.get("needs_lowbit", False))
        lowbit_params = int(auto_map_summary.get("lowbit_params", 0))
    elif a.width_map is None and float(sizing["bits"]) < 3.0 and (total_params or 0) > LOWBIT_GATE_WEIGHTS:
        needs_lowbit = True
        lowbit_params = int(total_params or 0)

    if needs_lowbit and not a.allow_lowbit:
        raise QuantizeError(
            f"plan places {lowbit_params / 1e9:.2f}B weights at 2/2.5-bit (> {LOWBIT_GATE_WEIGHTS / 1e9:.1f}B gate); "
            f"pass --allow-lowbit explicitly or raise target size"
        )

    # D2: Automatic MoE expert coverage sampling when --coverage is omitted
    if is_moe:
        eff_coverage = a.coverage if a.coverage is not None else "auto"
    else:
        if a.coverage is not None:
            raise QuantizeError("--coverage is for MoE models only")
        eff_coverage = None

    # C6: Quality tier mapping (fast=onesided, standard=twosided, max=twosided+effort 2x[+sensitivity unless fixed])
    is_fixed_width = (opts["bits"] is not None or a.width_map is not None)
    rounding_mode = "onesided" if quality == "fast" else "twosided"
    raw_effort = getattr(a, "effort", None)
    if raw_effort is not None:
        eff_effort: str | None = str(raw_effort).strip()
        if not eff_effort:
            raise QuantizeError("--effort must be a non-empty effort label (e.g. 1x, 2x, keep<N>)")
        effort_auto = False
    elif quality == "max":
        eff_effort = "2x"
        effort_auto = True
    else:
        eff_effort = None
        effort_auto = False

    stages: list[dict] = []

    # Stage 0 (D1): Calibration text ingestion when --text is raw .jsonl / .txt / dir / cat=path / hf:dataset
    if a.calib_rows is not None:
        eff_calib_rows = int(a.calib_rows)
    elif is_moe:
        eff_calib_rows = DEFAULT_MOE_BASE_CALIB_ROWS
    elif quality == "max":
        eff_calib_rows = DEFAULT_DENSE_MAX_CALIB_ROWS
    else:
        eff_calib_rows = DEFAULT_DENSE_CALIB_ROWS

    hout_rows: int | None = None
    eff_base_rows: int = eff_calib_rows
    eff_extra_cov: int = 0
    eff_seq_len: int = int(a.seq_len)
    if text_is_prebuilt:
        effective_text_dir = Path(parsed_text[0][1])
        pre_total, pre_base, pre_seq_len = _peek_prebuilt_calib_meta(effective_text_dir)
        if pre_seq_len is not None:
            eff_seq_len = pre_seq_len
        # P0-1: When prebuilt calib dir packs base + extra coverage rows for MoE auto-coverage,
        # hout MUST run on exact base_rows matching driver.py's calib_n!
        if is_moe and eff_coverage == "auto" and pre_base is not None:
            hout_rows = pre_base
            eff_base_rows = pre_base
            eff_extra_cov = max(0, pre_total - pre_base) if pre_total is not None else 0
        elif pre_total is not None:
            hout_rows = pre_total
            eff_base_rows = pre_total
        # Surface any recorded cross-document stitching in a prebuilt calibration manifest.
        try:
            _pm = json.loads((effective_text_dir / "manifest.json").read_text(encoding="utf-8"))
            _b_st = int(_pm.get("base_stitched_rows") or 0)
            if _b_st > 0:
                print(
                    f"[fitq quantize] WARNING: prebuilt calibration dir {effective_text_dir} contains "
                    f"{_b_st}/{_pm.get('base_rows', _pm.get('rows', '?'))} stitched base row(s) across document "
                    f"boundaries; on hybrid linear-attention/SSM models, prefer unbroken single-document rows >= {eff_seq_len} tokens.",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception:
            pass
    else:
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
        ingest_meta = {
            "specs": eff_text_specs,
            "model": str(model_dir),
            "out": str(effective_text_dir),
            "rows": eff_calib_rows,
            "extra_coverage_rows": eff_extra_cov,
            "seq_len": eff_seq_len,
            "domain_weights": eff_domain_weights,
            "no_stitch": bool(getattr(a, "no_stitch", False)),
            "pad_coverage_from_default": not bool(getattr(a, "no_coverage_pad", False)),
            "trust_remote_code": bool(getattr(a, "trust_remote_code", False)),
        }
        stages.append({
            "name": "ingest",
            "module": "fitq.text.ingest",
            "argv": ["--json-config", json.dumps(ingest_meta, sort_keys=True)],
            "config": ingest_meta,
        })

    # Optional sensitivity + plan_map stages when --quality max is chosen without precomputed --sensitivity DIR
    if runs_auto_sensitivity:
        sens_dir = work_dir / "sensitivity"
        sens_route_arg = ["--route-rows", "auto"]
        sens_argv = [
            "--model", str(model_dir),
            "--text", str(effective_text_dir),
            "--out", str(sens_dir),
            "--device", stage_device,
            *sens_route_arg,
        ]
        if opts["model_settings"]:
            sens_argv += ["--model-settings", opts["model_settings"]]
        if offload_argv:
            sens_argv += offload_argv
        sens_stage: dict = {
            "name": "sensitivity",
            "module": "fitq.budget.auto_sensitivity",
            "argv": sens_argv,
        }
        if len(gpus) > 1:
            n_g = len(gpus)
            clean_cache_dir = sens_dir / "clean_cache"
            clean_argv = [
                "--model", str(model_dir),
                "--text", str(effective_text_dir),
                "--out", str(sens_dir),
                "--device", "cuda:0",
                "--clean-cache", str(clean_cache_dir),
                "--clean-only",
                *sens_route_arg,
            ]
            if opts["model_settings"]:
                clean_argv += ["--model-settings", opts["model_settings"]]
            if offload_argv:
                clean_argv += offload_argv
            shard_specs = []
            shard_dirs = []
            for idx_g, gid in enumerate(gpus):
                sdir = sens_dir / f"shard_{idx_g}"
                shard_dirs.append(str(sdir))
                s_argv = [
                    "--model", str(model_dir),
                    "--text", str(effective_text_dir),
                    "--out", str(sdir),
                    "--device", "cuda:0",
                    "--shard", f"{idx_g}/{n_g}",
                    "--clean-cache", str(clean_cache_dir),
                    *sens_route_arg,
                ]
                if opts["model_settings"]:
                    s_argv += ["--model-settings", opts["model_settings"]]
                if offload_argv:
                    s_argv += offload_argv
                shard_specs.append({"gpu": gid, "out": str(sdir), "shard": f"{idx_g}/{n_g}", "argv": s_argv})
            sens_stage["multi_gpu"] = {
                "mode": "shard_merge",
                "gpus": list(gpus),
                "clean_cache_dir": str(clean_cache_dir),
                "clean_argv": clean_argv,
                "shards": shard_specs,
                "merge_argv": ["--merge", *shard_dirs, "--out", str(sens_dir)],
            }
        stages.append(sens_stage)

        plan_map_out = Path(effective_width_map) if effective_width_map else (work_dir / "auto_width_map.json")
        effective_width_map = str(plan_map_out)
        plan_map_cfg = {
            "model": str(model_dir),
            "sensitivity_dir": str(sens_dir),
            "out_map": str(plan_map_out),
            "out_result": str(work_dir / "plan_map_result.json"),
            "bpw": opts["bpw"] if (opts["bpw"] is not None or opts["target_gb"] is not None or opts["vram_gib"] is not None) else 4.0,
            "target_gb": opts["target_gb"],
            "vram_gib": opts["vram_gib"],
            "cards": opts["cards"],
            "context_tokens": opts["context_tokens"],
            "users": opts["users"],
            "kv_dtype": opts["kv_dtype"],
            "reserve_gib": opts["reserve_gib"],
            "drafter": opts["drafter"],
            "include_vision_vram": opts["include_vision_vram"],
            "vision": opts["vision"],
            "mtp": opts["mtp"],
            "embedding": opts["embedding"],
            "prefer_speed": opts["prefer_speed"],
            "tp_safe": opts["tp_safe"],
            "model_settings": opts["model_settings"],
            "quality": quality,
            "per_expert": per_expert_opt,
            "allow_lowbit": bool(a.allow_lowbit),
        }
        stages.append({
            "name": "plan_map",
            "module": "fitq.budget.automap",
            "argv": ["--json-config", json.dumps(plan_map_cfg, sort_keys=True)],
            "config": plan_map_cfg,
        })

    # Stage 1: H_out statistics (skipped on --quality fast or when precomputed --hout is provided)
    # P0-1: ALWAYS pass --rows <base_rows> when known so MoE auto-coverage never mismatches driver.py!
    # R6: Prefer --row-chunk off --segment auto when disk space suffices (avoids segment=1 model-read thrashing);
    #     under multi-GPU auto chunking pass --mem-divisor len(gpus) so N shards never oversubscribe /dev/shm!
    # R7: Pass --max-minutes 0 so hout never hits the 45-min default timeout and kills sibling shards!
    # B3: Use --sums split (exact BF16 hi+lo split tensor cores on CUDA; matched by driver --hout-sums split).
    hout_dir = Path(a.hout) if a.hout else (work_dir / "hout")
    hout_built_here = rounding_mode == "twosided" and a.hout is None
    n_est_rows = hout_rows if hout_rows is not None else eff_calib_rows
    n_layers_i = int(info.get("n_layers") or 1)
    lp_dict = lp_info if isinstance(lp_info, dict) else {}
    n_apps_i = int(info.get("n_apps") or sum(int(lp_dict.get(l, 1)) for l in range(n_layers_i)))
    hc_mult = int(info.get("hc_mult") or 1)
    has_history = bool(info.get("has_history", False))
    carry_mult = info.get("carry_mult")
    if hc_mult <= 1:
        try:
            _raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            _tc = st.text_config(_raw_cfg) if hasattr(st, "text_config") else (_raw_cfg.get("text_config") or _raw_cfg)
            hc_mult = max(1, int(_tc.get("hc_count") or _tc.get("hc_mult") or 1))
        except Exception:
            hc_mult = 1
    if hout_built_here:
        est_hout_seg = _estimate_hout_segment(
            n_layers=n_layers_i,
            hidden_size=int(info.get("hidden_size") or 4096),
            total_params=int(total_params or 0),
            is_looped=is_looped,
            has_history=has_history,
            gpus=gpus,
            stage_device=stage_device,
        )
        hout_row_chunk = _select_hout_row_chunk(
            work_dir,
            n_layers=n_layers_i,
            hidden_size=int(info.get("hidden_size") or 4096),
            n_rows=n_est_rows,
            seq_len=eff_seq_len,
            is_looped=is_looped,
            has_history=has_history,
            hc_mult=hc_mult,
            carry_mult=carry_mult,
            n_apps=n_apps_i,
            segment=est_hout_seg,
        )
        hout_argv = [
            "--model", str(model_dir),
            "--text", str(effective_text_dir),
            "--out", str(hout_dir),
            "--device", stage_device,
            "--threads", str(a.threads),
            "--experts", "off",
            "--sums", "split",
            "--row-chunk", hout_row_chunk,
            "--segment", "auto",
            "--max-minutes", "0",
        ]
        if hout_rows is not None:
            hout_argv += ["--rows", str(hout_rows)]
        if opts["model_settings"]:
            hout_argv += ["--model-settings", opts["model_settings"]]
        if offload_argv:
            hout_argv += offload_argv
        if effective_width_map:
            hout_argv += ["--width-map", str(effective_width_map)]
        hout_stage: dict = {"name": "hout", "module": "fitq.convert.hout", "argv": hout_argv}
        defer_hout_disk = (not bool(a.dry_run)) and (work_dir / "pipeline_state.json").is_file()
        mg_hout = _build_hout_waves_plan(
            work_dir=work_dir,
            hout_dir=hout_dir,
            model_dir=model_dir,
            effective_text_dir=effective_text_dir,
            gpus=gpus,
            stage_device=stage_device,
            threads=int(a.threads),
            hout_row_chunk=hout_row_chunk,
            hout_rows=hout_rows,
            n_est_rows=n_est_rows,
            n_apps=n_apps_i,
            seq_len=eff_seq_len,
            hidden_size=int(info.get("hidden_size") or 4096),
            hc_mult=hc_mult,
            is_looped=is_looped,
            model_settings=opts["model_settings"],
            has_history=has_history,
            carry_mult=carry_mult,
            segment=est_hout_seg,
            width_map=effective_width_map,
            defer_disk_error=defer_hout_disk,
            offload_argv=offload_argv,
        )
        if mg_hout is not None:
            if mg_hout.get("mode") == "deferred_disk_error":
                hout_stage["disk_error"] = mg_hout["error"]
            else:
                hout_stage["multi_gpu"] = mg_hout
        stages.append(hout_stage)

    # Stage 2: FITQ 1.0 conversion
    # P1-2: ALWAYS pass --keep-work to driver so verify runs BEFORE work_dir cleanup!
    # R3: Pass --quality-rows 0 whenever no --check-text is provided (avoids redundant safetensors reloads + qbytes_cpu!).
    # R4: Pass --capture-spill on non-looped MoE models (multi-GB RAM savings + avoids worker stalls!).
    # R9: Size --calib-bs from seq_len so --seq-len > 4096 never crashes driver.py!
    head_default = rules.HEAD_FAST_DEFAULT if info.get("lm_head_16_aligned", True) else "int8row"
    head_width = (
        str(auto_map_summary.get("head_width") or head_default)
        if auto_map_summary is not None
        else head_default
    )
    conv_out = out_dir
    conv_work = work_dir
    eff_calib_bs = _compute_calib_bs(
        eff_seq_len,
        n_layers=n_layers_i,
        total_params=int(total_params or 0),
        gpus=gpus,
        stage_device=stage_device,
    )
    conv_argv = [
        "--model", str(model_dir),
        "--text", str(effective_text_dir),
        "--bits", str(sizing["bits"]),
        "--format", "1.0",
        "--out", str(conv_out),
        "--work", str(conv_work),
        "--device", stage_device,
        "--threads", str(a.threads),
        "--calib-bs", str(eff_calib_bs),
        "--rounding", rounding_mode,
        "--protect", "auto",
        "--head", head_width,
        "--vision", _VISION_TO_DRIVER[opts["vision"]],
        "--mtp", _MTP_TO_DRIVER[opts["mtp"]],
        "--quality-rows", "0",
        "--keep-work" if a.keep_work else "--defer-work-cleanup",
    ]
    if opts["embedding"] != "int8row":
        conv_argv += ["--embedding", opts["embedding"]]
    if getattr(a, "low_disk", False):
        conv_argv.append("--low-disk")
    if offload_argv:
        conv_argv += offload_argv
    if is_moe and not is_looped:
        conv_argv.append("--capture-spill")
    if info.get("has_table"):
        conv_argv += ["--table", rules.TABLE_DEFAULT]
    if opts["model_settings"]:
        conv_argv += ["--model-settings", opts["model_settings"]]
    if eff_coverage is not None:
        conv_argv += ["--coverage", str(eff_coverage)]
        if is_moe and eff_coverage == "auto":
            if eff_base_rows > 0:
                eff_cover_cap = 1.0 + float(eff_extra_cov) / float(eff_base_rows)
                conv_argv += ["--moe-cover-cap", f"{eff_cover_cap:.12g}"]
            d_in_cov = int(info.get("hidden_size") or 0)
            if d_in_cov > 0:
                conv_argv += ["--moe-cover-n", str(max(256, 2 * d_in_cov))]
    if rounding_mode == "twosided":
        conv_argv += ["--hout", str(hout_dir)]
        if hout_built_here:
            conv_argv += ["--hout-sums", "split", "--hout-internal"]
        else:
            # A-P1-1: Auto-detect --hout-sums mode from precomputed --hout DIR's manifest.json
            man_h = Path(hout_dir) / "manifest.json"
            if man_h.is_file():
                try:
                    h_doc = json.loads(man_h.read_text(encoding="utf-8"))
                    h_arith = h_doc.get("arith") if isinstance(h_doc, dict) else None
                    h_sums = h_arith.get("sums") if isinstance(h_arith, dict) else None
                    if h_sums in ("split", "bf16"):
                        conv_argv += ["--hout-sums", str(h_sums)]
                except (OSError, json.JSONDecodeError):
                    pass
    if effective_width_map:
        conv_argv += ["--width-map", str(effective_width_map)]
    has_split_groups = bool(auto_map_summary is not None and auto_map_summary.get("per_expert"))
    if not has_split_groups and a.width_map is not None:
        # A-P1-3: Inspect explicit --width-map for per-expert split keys -> pass --allow-split-groups
        try:
            wm_doc = json.loads(Path(a.width_map).read_text(encoding="utf-8"))
            wm_groups = wm_doc.get("groups") if isinstance(wm_doc, dict) else None
            if isinstance(wm_groups, dict):
                has_split_groups = any(
                    re.search(r"\.experts\.\d+\.(gate_up|down)$", str(k))
                    for k in wm_groups
                )
        except (OSError, json.JSONDecodeError):
            pass
    if has_split_groups:
        conv_argv.append("--allow-split-groups")
    if a.allow_lowbit or needs_lowbit:
        conv_argv.append("--allow-lowbit")
    if opts["tp_safe"] > 1:
        conv_argv += ["--tp-safe", str(opts["tp_safe"])]
    applied_effort: str | None = None
    if eff_effort is not None:
        base_code = default_code(sizing["bits"])
        eff_supported = (eff_effort == "2x" and base_code in ASYM_MAX_EFFORT) or (
            base_code is not None and effort_ok(base_code, eff_effort)
        )
        if (not effort_auto) or eff_supported:
            conv_argv += ["--effort", eff_effort]
            applied_effort = eff_effort

    conv_stage: dict = {"name": "convert", "module": "fitq.convert.driver", "argv": conv_argv}
    if effort_auto:
        conv_stage["effort_auto"] = True
    if is_looped:
        eff_carry_i = max(1, int(carry_mult)) if carry_mult is not None else max(hc_mult, 9)
        loop_early_b = max(0, n_apps_i - n_layers_i) * n_est_rows * eff_seq_len * int(info.get("hidden_size") or 4096) * 2
        loop_stream_b = 2 * eff_carry_i * n_est_rows * eff_seq_len * int(info.get("hidden_size") or 4096) * 2
        conv_stage["looped_scratch_bytes"] = int(loop_early_b + loop_stream_b)
    if len(gpus) > 1:
        cap_shards = ["--capture-shards", str(len(gpus))]
        if is_moe and not is_looped:
            # R1: Lead owns gpus[0] exclusively -> --lead-claim-idle-min 0 --lead-claim-grace-min 0 so GPU 0 never sits idle!
            # R8: Size --tap-chunk for multi-GPU MoE load balance (multiple of 16, [16..64]).
            tap_extra: list[str] = []
            n_exp = int(info.get("n_experts") or 0)
            if n_exp > 0:
                tap_extra = ["--tap-chunk", str(_compute_moe_tap_chunk(n_exp, len(gpus)))]
            lead_argv = [
                *conv_argv,
                *tap_extra,
                "--expert-workers",
                *cap_shards,
                "--pipeline", "2",
                "--lead-claim-idle-min", "0",
                "--lead-claim-grace-min", "0",
            ]
            workers = [
                {"gpu": gid, "argv": [*conv_argv, *tap_extra, "--worker", *cap_shards]}
                for gid in gpus[1:]
            ]
            conv_stage["multi_gpu"] = {
                "mode": "moe_lead_workers",
                "gpus": list(gpus),
                "work_dir": str(conv_work),
                "lead": {"gpu": gpus[0], "argv": lead_argv},
                "workers": workers,
            }
        elif not is_looped:
            # Dense multi-GPU capture + comp_advance + intra-layer linear + lm_head sharding (bit-exact across all dense models).
            lead_argv = [*conv_argv, "--expert-workers", *cap_shards]
            workers = [
                {"gpu": gid, "argv": [*conv_argv, "--worker", *cap_shards]}
                for gid in gpus[1:]
            ]
            conv_stage["multi_gpu"] = {
                "mode": "dense_lead_workers",
                "gpus": list(gpus),
                "work_dir": str(conv_work),
                "lead": {"gpu": gpus[0], "argv": lead_argv},
                "workers": workers,
            }
        elif is_moe:
            # T1.5: Looped MoE multi-GPU capture + expert-worker rounding (no --pipeline; spills calls across applications).
            tap_extra = []
            n_exp = int(info.get("n_experts") or 0)
            if n_exp > 0:
                tap_extra = ["--tap-chunk", str(_compute_moe_tap_chunk(n_exp, len(gpus)))]
            lead_argv = [
                *conv_argv,
                *tap_extra,
                "--expert-workers",
                *cap_shards,
                "--capture-spill",
            ]
            workers = [
                {"gpu": gid, "argv": [*conv_argv, *tap_extra, "--worker", *cap_shards, "--capture-spill"]}
                for gid in gpus[1:]
            ]
            conv_stage["multi_gpu"] = {
                "mode": "looped_moe_lead_workers",
                "gpus": list(gpus),
                "work_dir": str(conv_work),
                "lead": {"gpu": gpus[0], "argv": lead_argv},
                "workers": workers,
            }
        else:
            conv_stage["multi_gpu"] = {
                "mode": "looped_single_gpu",
                "gpus": [gpus[0]],
                "all_gpus": list(gpus),
                "note": "looped dense conversion runs serially on 1 GPU; H_out and sensitivity use all N GPUs",
            }
    stages.append(conv_stage)

    # Final stage: Automatic verification + model.fitq.sha256 receipt
    stages.append({
        "name": "verify",
        "module": "fitq.verify",
        "argv": [str(out_dir), "--write-sha256"],
    })

    plan = {
        "format": "fitq-quantize-plan/2",
        "model": str(model_dir),
        "model_settings": st.name,
        "moe": is_moe,
        "looped": is_looped,
        "total_params": total_params,
        "quality": quality,
        "effort": applied_effort,
        "prefer_speed": opts["prefer_speed"],
        "vision": opts["vision"],
        "mtp": opts["mtp"],
        "embedding": opts["embedding"],
        "tp_safe": opts["tp_safe"],
        "gpus": gpus,
        "coverage": eff_coverage,
        "sizing": sizing,
        "fitq_format": "1.0",
        "out": str(out_dir),
        "work": str(work_dir),
        "keep_work": bool(a.keep_work),
        "low_disk": bool(getattr(a, "low_disk", False)),
        "stages": stages,
    }
    if auto_map_summary is not None:
        plan["auto_width_map"] = auto_map_summary

    if not opts["quality_explicit"]:
        eff_str = f"{applied_effort} effort" if applied_effort else "1x effort"
        if is_fixed_width:
            print(
                f"[fitq quantize] quality=max + {eff_str} (default for fixed --bits/--width-map: "
                f"two-sided Hessians + {eff_str}, no sensitivity scan; "
                f"pass --quality standard or --quality fast for quicker runs)",
                file=sys.stderr,
                flush=True,
            )
        elif opts["sensitivity"] is not None:
            print(
                f"[fitq quantize] quality=max (default — highest quality: reusing --sensitivity + "
                f"two-sided Hessians + {eff_str}; "
                f"pass --quality standard or --quality fast for quicker runs)",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"[fitq quantize] quality=max (default — highest quality: sensitivity allocation + "
                f"two-sided Hessians + {eff_str}; "
                f"pass --quality standard or --quality fast for quicker runs)",
                file=sys.stderr,
                flush=True,
            )
    return plan, auto_map_doc


def build_plan(a: argparse.Namespace) -> dict:
    """Validate inputs and construct the deterministic multi-stage execution plan (no filesystem side effects)."""
    plan, _ = _build_plan_with_automap(a)
    return plan


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq quantize",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    g_io = p.add_argument_group("Model & Output")
    g_io.add_argument("--model", required=True, help="Local Hugging Face model directory or Hub repo ID (e.g. Qwen/Qwen3-8B)")
    g_io.add_argument("--out", required=True, help="Output FITQ model folder (model.fitq + tokenizer/configs)")
    g_io.add_argument("--text", action="append", default=None, metavar="SRC",
                      help="Calibration text: packed dir, .jsonl/.jsonl.gz/.txt file, dir, category=path.jsonl, or hf:dataset "
                           "(repeatable; default: bundled 6-domain calibration corpus)")

    g_hw = p.add_argument_group("Target Serving Hardware / Size")
    g_exec = p.add_argument_group("Conversion Execution")
    g_adv = p.add_argument_group("Advanced")

    add_targeting_arguments(p, hw_group=g_hw, opt_group=g_io, adv_group=g_adv)

    g_exec.add_argument("--gpus", default=None, metavar="SPEC",
                        help="GPUs to convert on: comma-separated IDs (e.g. 0,1,2,3) or 'auto'")
    g_exec.add_argument("--calib-rows", type=int, default=None,
                        help="Base calibration rows to pack from plain text (default: auto — 256 dense max [default], 128 dense standard/fast & MoE)")
    g_exec.add_argument("--coverage-rows", type=int, default=None,
                        help="Extra MoE coverage pool rows to pack from plain text (default: auto-sized from expert count)")
    g_exec.add_argument("--seq-len", type=int, default=2048, help="Sequence length per packed calibration row (default: 2048)")
    g_exec.add_argument("--domain-weights", default=None, metavar="CAT=W,...",
                        help="Optional category weights for plain text ingestion (e.g. code=0.6,chat=0.4)")
    g_exec.add_argument("--no-stitch", action="store_true",
                        help="Refuse to concatenate short documents across row boundaries during text ingestion "
                             "(recommended for hybrid linear-attention/SSM models)")
    g_exec.add_argument("--no-coverage-pad", action="store_true",
                        help="MoE only: refuse instead of padding missing extra coverage rows from bundled default_calib "
                             "when custom --text has fewer rows than base + coverage")
    g_exec.add_argument("--dry-run", action="store_true", help="Validate inputs and print the stage plan JSON without running")

    g_adv.add_argument("--effort", default=None, metavar="EFFORT",
                       help="Search effort label for trellis codes: 1x, 2x (asymmetric max effort: t2=2048, "
                            "t2p5=1024, t3=512 constrained, t3p5..t6=1024 dense / 512 routed), or keep<N> "
                            "(default: 2x on default/--quality max, 1x on explicit --quality standard/fast)")
    g_adv.add_argument("--width-map", default=None, help="Optional explicit mixed-width map (from 'fitq plan --write-map')")
    g_adv.add_argument("--hout", default=None, help="Precomputed H_out statistics dir (skips hout stage)")
    g_adv.add_argument("--no-per-expert", action="store_false", dest="per_expert", default=None,
                       help="MoE only: disable per-expert mixed widths even when sensitivity routing counts are present")
    g_adv.add_argument("--coverage", default=None, help="MoE coverage override: DIR | auto (default on MoE) | none")
    g_adv.add_argument("--work", default=None, help="Work directory (default: <out>.work)")
    g_adv.add_argument("--keep-work", action="store_true", help="Keep work directory after verified completion")
    g_adv.add_argument("--low-disk", action="store_true",
                       help="Delete each work/layers/*.pt checkpoint immediately after copying it into model.fitq "
                            "(disables crash-resume during final assembly; cannot be combined with --keep-work)")
    g_adv.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"],
                       help="Within-layer MoE expert CPU offload: auto (default, triggers only when a layer's experts "
                            "exceed GPU VRAM headroom) | always | never")
    g_adv.add_argument("--offload-expert-chunk", type=int, default=None, metavar="N",
                       help="Experts per GPU transfer chunk when --offload-experts is active (default: auto <= 4 GiB/chunk)")
    g_adv.add_argument("--allow-lowbit", action="store_true", help="Allow >1B weights at 2/2.5-bit")
    g_adv.add_argument("--device", default="cuda", help="Target device when --gpus is omitted (default: cuda)")
    g_adv.add_argument("--threads", type=int, default=6, help="CPU worker threads (default: 6)")
    g_adv.add_argument("--trust-remote-code", action="store_true",
                       help="Allow executing custom modeling/tokenizer code from Hugging Face checkpoints")

    # Hidden backward-compatible / non-Day-1 flags (accepted silently)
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
            domain_weights=cfg["domain_weights"],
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
        print(
            f"[fitq quantize] ingested {man['rows']}x{man['seq_len']} calibration rows "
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


def _run_plan_map_stage(stage: dict) -> int:
    """Re-run unified ``automap.generate(..., alloc='sensitivity')`` after ``auto_sensitivity`` completes."""
    cfg = stage["config"]
    try:
        gen = automap.generate(
            Path(cfg["model"]),
            bpw=cfg["bpw"],
            target_gb=cfg["target_gb"],
            vram_gib=cfg["vram_gib"],
            cards=cfg["cards"],
            context_tokens=cfg["context_tokens"],
            users=cfg["users"],
            kv_dtype=cfg["kv_dtype"],
            reserve_gib=cfg["reserve_gib"],
            drafter=cfg["drafter"],
            include_vision_vram=cfg["include_vision_vram"],
            vision=cfg["vision"],
            mtp=cfg["mtp"],
            embedding=cfg.get("embedding", "int8row"),
            prefer_speed=cfg["prefer_speed"],
            tp_safe=cfg["tp_safe"],
            alloc="sensitivity",
            sensitivity_dir=Path(cfg["sensitivity_dir"]),
            model_settings=cfg["model_settings"],
            quality=cfg["quality"],
            per_expert=cfg.get("per_expert"),
            allow_lowbit=bool(cfg.get("allow_lowbit", False)),
        )
        s = gen["summary"]
        if s.get("needs_lowbit") and not cfg.get("allow_lowbit"):
            raise automap.AutoMapError(
                f"sensitivity plan places {s['lowbit_params'] / 1e9:.2f}B weights at 2/2.5-bit "
                f"(> {LOWBIT_GATE_WEIGHTS / 1e9:.1f}B gate); pass --allow-lowbit explicitly or raise target size"
            )
        automap.write_width_map(gen["width_map"], Path(cfg["out_map"]))
        result_rec = {
            "head_width": str(s.get("head_width") or rules.HEAD_FAST_DEFAULT),
            "bits": automap.nearest_valid_bits(s["target_bpw"]),
            "needs_lowbit": bool(s.get("needs_lowbit", False)),
            "per_expert": bool(s.get("per_expert", False)),
            "predicted_bpw": s["predicted_bpw"],
            "predicted_gb": s["predicted_gb"],
        }
        atomic_write_json(Path(cfg["out_result"]), result_rec, indent=2, sort_keys=True, trailing_newline=True)
        print(
            f"[fitq quantize] sensitivity plan_map -> {cfg['out_map']} "
            f"(bpw={s['predicted_bpw']:.2f}, head={result_rec['head_width']}, per_expert={result_rec['per_expert']})",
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
    if head_w:
        if "--head" in out:
            out[out.index("--head") + 1] = str(head_w)
        else:
            out += ["--head", str(head_w)]
    if rec.get("bits") is not None and "--bits" in out:
        out[out.index("--bits") + 1] = str(rec["bits"])
        if effort_auto:
            new_code = default_code(rec["bits"])
            if "--effort" in out:
                e_idx = out.index("--effort")
                cur_eff = out[e_idx + 1]
                cur_ok = (cur_eff == "2x" and new_code in ASYM_MAX_EFFORT) or (
                    new_code is not None and effort_ok(new_code, cur_eff)
                )
                if not cur_ok:
                    del out[e_idx : e_idx + 2]
            elif new_code is not None and (new_code in ASYM_MAX_EFFORT or effort_ok(new_code, "2x")):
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
        if isinstance(wpp, dict):
            rebuilt = _build_hout_waves_plan(
                work_dir=Path(wpp["work_dir"]),
                hout_dir=Path(wpp["hout_dir"]),
                model_dir=Path(wpp["model_dir"]),
                effective_text_dir=Path(wpp["effective_text_dir"]),
                gpus=list(wpp.get("all_gpus") or []),
                stage_device=str(wpp["stage_device"]),
                threads=int(wpp["threads"]),
                hout_row_chunk=str(wpp["hout_row_chunk"]),
                hout_rows=actual_base,
                n_est_rows=actual_base,
                n_apps=int(wpp["n_apps"]),
                seq_len=int(wpp["seq_len"]),
                hidden_size=int(wpp["hidden_size"]),
                hc_mult=int(wpp["hc_mult"]),
                is_looped=bool(wpp["is_looped"]),
                model_settings=wpp.get("model_settings"),
                has_history=bool(wpp.get("has_history", False)),
                carry_mult=wpp.get("carry_mult"),
                segment=int(wpp.get("segment", 1)),
                offload_argv=list(wpp.get("offload_argv") or ()),
                width_map=wpp.get("width_map"),
            )
            if rebuilt is None:
                st.pop("multi_gpu", None)
            else:
                # Preserve any extra trailing flags originally attached after --merge <shard_dirs>
                old_ma = list(mg.get("merge_argv") or [])
                if "--merge" in old_ma:
                    omi = old_ma.index("--merge")
                    oend = omi + 1
                    while oend < len(old_ma) and not str(old_ma[oend]).startswith("-"):
                        oend += 1
                    if oend < len(old_ma):
                        rebuilt["merge_argv"] = list(rebuilt["merge_argv"]) + old_ma[oend:]
                st["multi_gpu"] = rebuilt
            return st
        all_gpus = list(mg["gpus"])
        ranges = compute_row_ranges(actual_base, len(all_gpus))
        new_shards = []
        shard_dirs = []
        for idx_g, (r0, r1) in enumerate(ranges):
            sh = dict(mg["shards"][idx_g])
            sa = list(sh["argv"])
            if "--rows" in sa:
                sa[sa.index("--rows") + 1] = str(actual_base)
            if "--row-range" in sa:
                sa[sa.index("--row-range") + 1] = f"{r0}:{r1}"
            sh["row_range"] = f"{r0}:{r1}"
            sh["argv"] = sa
            new_shards.append(sh)
            if "--out" in sa:
                shard_dirs.append(sa[sa.index("--out") + 1])
        ma = list(mg["merge_argv"])
        if "--rows" in ma:
            ma[ma.index("--rows") + 1] = str(actual_base)
        if "--merge" in ma:
            # Replace ONLY the shard directory arguments immediately following --merge, preserving all other flags!
            mi = ma.index("--merge")
            end = mi + 1
            while end < len(ma) and not str(ma[end]).startswith("-"):
                end += 1
            ma = ma[: mi + 1] + shard_dirs + ma[end:]
        mg["gpus"] = all_gpus[: len(ranges)]
        mg["shards"] = new_shards
        mg["merge_argv"] = ma
        st["multi_gpu"] = mg
    return st


def _terminate_procs(procs: list[subprocess.Popen]) -> None:
    import signal as _sig

    def _sig_proc(p: subprocess.Popen, sig: int) -> None:
        if os.name == "posix":
            try:
                os.killpg(p.pid, sig)
                return
            except ProcessLookupError:
                return
            except OSError:
                pass
        try:
            if sig == _sig.SIGKILL:
                p.kill()
            else:
                p.terminate()
        except OSError:
            pass

    for p in procs:
        if p.poll() is None:
            _sig_proc(p, _sig.SIGTERM)
    for p in procs:
        if p.poll() is None:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                _sig_proc(p, _sig.SIGKILL)
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        elif os.name == "posix":
            # Parent exited already; ensure any orphaned grandchildren in its process group are cleaned up.
            _sig_proc(p, _sig.SIGKILL)


def _is_safe_work_dir_to_delete(
    work_dir: Path,
    out_dir: Path,
    protected_paths: list[Path | str] | None = None,
) -> bool:
    """Refuse to rmtree work_dir if --out or any input path equals or is nested inside --work (or work_dir is root)."""
    try:
        w = work_dir.resolve()
        checks = [out_dir.resolve()]
        for p in (protected_paths or ()):
            if p is not None:
                checks.append(Path(p).resolve())
    except OSError:
        return False
    if w == w.parent:
        return False
    for target in checks:
        if w == target or w in target.parents:
            return False
    return True


def _has_valid_hout_manifest(out_dir: Path | None) -> bool:
    """Return True iff ``out_dir/manifest.json`` exists on disk and parses as a JSON object."""
    if out_dir is None:
        return False
    man_p = out_dir / "manifest.json"
    if not man_p.is_file():
        return False
    try:
        data = json.loads(man_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict)


def _run_parallel_shard_merge(
    stage: dict,
    *,
    extra_env: dict[str, str] | None = None,
    keep_work: bool = False,
) -> int:
    """Run shard subprocesses in parallel (supporting sequential disk-bounded waves for ``hout``), then run merge."""
    mg = stage["multi_gpu"]
    mod = stage["module"]
    waves: list[list[dict]] = mg["waves"] if "waves" in mg else [mg["shards"]]
    is_hout = stage.get("name") == "hout"

    # Populate shared clean-pass cache once on GPU 0 before parallel sensitivity shards (avoids N× redundant clean passes)
    clean_argv = mg.get("clean_argv")
    clean_cache_dir = mg.get("clean_cache_dir")
    if clean_argv and clean_cache_dir:
        if not (Path(clean_cache_dir) / "clean_meta.json").is_file():
            lead_gpu = str((mg.get("gpus") or ["0"])[0])
            print(f"[fitq quantize] stage={stage['name']} building shared clean cache on GPU {lead_gpu}", flush=True)
            c_env = dict(extra_env or {})
            c_env["CUDA_VISIBLE_DEVICES"] = lead_gpu
            rc_clean = _run_stage_subprocess(mod, list(clean_argv), extra_env=c_env)
            if rc_clean != 0:
                return rc_clean

    merge_argv = list(mg.get("merge_argv") or [])
    merge_out_dir: Path | None = None
    if "--out" in merge_argv and merge_argv.index("--out") + 1 < len(merge_argv):
        merge_out_dir = Path(merge_argv[merge_argv.index("--out") + 1])
    has_follow_state = bool(is_hout and merge_out_dir is not None and (merge_out_dir / "follow.json").is_file())
    if has_follow_state or (
        is_hout
        and len(waves) == 1
        and len(waves[0]) > 1
        and not keep_work
        and "--merge" in merge_argv
        and all(sh.get("out") for sh in waves[0])
    ):
        merge_mode = MergeMode.FOLLOW_CONSUME
    else:
        merge_mode = MergeMode.BATCH
    follow_proc: subprocess.Popen | None = None

    for w_idx, wave_shards in enumerate(waves):
        if len(waves) > 1:
            print(
                f"[fitq quantize] stage={stage['name']} wave={w_idx + 1}/{len(waves)} "
                f"shards={len(wave_shards)}",
                flush=True,
            )
        procs: list[tuple[str, dict, subprocess.Popen]] = []
        try:
            for sh in wave_shards:
                s_out = sh.get("out")
                # A1-P0-1: Resume-safe skip ONLY after verifying manifest.json covers exact expected [r0, r1)!
                if is_hout and s_out and (Path(s_out) / "manifest.json").is_file():
                    man_p = Path(s_out) / "manifest.json"
                    try:
                        man = json.loads(man_p.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError) as e:
                        raise QuantizeError(f"hout shard {s_out}: unreadable manifest.json ({e})") from None
                    if not isinstance(man, dict):
                        raise QuantizeError(f"hout shard {s_out}: manifest.json must be a JSON object")
                    rr = sh.get("row_range")
                    if rr and ":" in str(rr):
                        try:
                            want_r0, want_r1 = (int(x) for x in str(rr).split(":", 1))
                            got_r0 = int(man.get("row0", 0))
                            got_rows = int(man.get("rows", -1))
                        except (TypeError, ValueError) as e:
                            raise QuantizeError(
                                f"hout shard {s_out}: malformed row0/rows in manifest.json ({e})"
                            ) from None
                        if got_r0 != want_r0 or got_rows != (want_r1 - want_r0):
                            raise QuantizeError(
                                f"hout shard {s_out}: existing manifest covers row0={got_r0} rows={got_rows} "
                                f"but wave plan expects {want_r0}:{want_r1}; use a fresh --work directory"
                            )
                    continue
                # Resume-safe skip for completed multi-GPU sensitivity shards
                if not is_hout and s_out and sh.get("shard") and "/" in str(sh["shard"]):
                    si_s, sn_s = str(sh["shard"]).split("/", 1)
                    sf_p = Path(s_out) / f"shard_{si_s}_of_{sn_s}.json"
                    if sf_p.is_file():
                        try:
                            json.loads(sf_p.read_text(encoding="utf-8"))
                            continue
                        except (OSError, json.JSONDecodeError):
                            pass
                env_i = dict(extra_env or {})
                gid = sh.get("gpu")
                if gid is not None:
                    env_i["CUDA_VISIBLE_DEVICES"] = str(gid)
                lbl = str(gid) if gid is not None else "cpu/default"
                procs.append((lbl, sh, _spawn_stage_subprocess(mod, sh["argv"], extra_env=env_i or None)))
            if merge_mode == MergeMode.FOLLOW_CONSUME and procs:
                follow_argv = [
                    *merge_argv,
                    "--follow",
                    "--consume",
                    "--poll-sec", "15",
                    "--max-minutes", "0",
                ]
                follow_proc = _spawn_stage_subprocess(mod, follow_argv, extra_env=extra_env)
            bad_rc = 0
            for lbl, _sh, proc in procs:
                rc = proc.wait()
                if rc != 0:
                    print(f"[fitq quantize] stage={stage['name']} gpu={lbl} exited with code {rc}", file=sys.stderr)
                    if bad_rc == 0:
                        bad_rc = rc
                    _terminate_procs([p for _, _, p in procs if p is not proc] + ([follow_proc] if follow_proc else []))
            if bad_rc != 0:
                return bad_rc
        except BaseException:
            _terminate_procs([p for _, _, p in procs] + ([follow_proc] if follow_proc else []))
            raise
        # Live Bug #2: Delete bulky transient work/ subdir of every completed hout shard BEFORE starting next wave!
        if is_hout:
            for sh in wave_shards:
                s_out = sh.get("out")
                if s_out:
                    s_path = Path(s_out)
                    w_sub = s_path / "work"
                    if w_sub.is_dir() and (s_path / "manifest.json").is_file():
                        shutil.rmtree(w_sub, ignore_errors=True)

    if follow_proc is not None:
        try:
            merge_rc = int(follow_proc.wait())
        except BaseException:
            _terminate_procs([follow_proc])
            raise
    elif merge_mode == MergeMode.FOLLOW_CONSUME:
        # All shards already completed (e.g. resumed after follow/consume stubbed shards): finalize via --follow --consume!
        follow_argv = [
            *merge_argv,
            "--follow",
            "--consume",
            "--poll-sec", "5",
            "--max-minutes", "0",
        ]
        merge_rc = _run_stage_subprocess(mod, follow_argv, extra_env=extra_env)
    else:
        merge_rc = _run_stage_subprocess(mod, merge_argv, extra_env=extra_env)
    # Remove redundant hout_shard_* directories immediately after a successful merge
    # once hout/manifest.json is verified on disk (even with --keep-work, since hout/
    # holds the complete merged output and pipeline_state.json marks hout as done).
    if merge_rc == 0 and is_hout and _has_valid_hout_manifest(merge_out_dir):
        assert merge_out_dir is not None
        merged_res = merge_out_dir.resolve()
        removed = 0
        for wave_shards in waves:
            for sh in wave_shards:
                s_out = sh.get("out")
                if not s_out:
                    continue
                s_path = Path(s_out)
                if not s_path.is_dir():
                    continue
                s_res = s_path.resolve()
                if s_res == merged_res or s_res in merged_res.parents:
                    continue
                shutil.rmtree(s_path, ignore_errors=True)
                removed += 1
        if removed:
            print(
                f"[fitq quantize] cleaned up {removed} merged hout shard dir(s) after verifying {merge_out_dir / 'manifest.json'}",
                flush=True,
            )
    # The shared sensitivity clean cache (every layer's FP32 hidden states: ~70 GB on a 42-layer 3072x4-wide model)
    # is only read by the shards; drop it once the merged sensitivity.json exists.
    if merge_rc == 0 and not is_hout and clean_cache_dir and merge_out_dir is not None \
            and (merge_out_dir / "sensitivity.json").is_file() and Path(clean_cache_dir).is_dir():
        shutil.rmtree(clean_cache_dir, ignore_errors=True)
        print(f"[fitq quantize] removed sensitivity clean cache {clean_cache_dir} after merge", flush=True)
    return merge_rc


def _run_moe_lead_workers(stage: dict, plan_map_result_path: Path | None, *, init_timeout_s: float = 3600.0) -> int:
    """Run MoE lead (`--expert-workers --pipeline 2`) on gpus[0] + N-1 workers (`--worker`) on gpus[1:]."""
    mg = stage["multi_gpu"]
    mod = stage["module"]
    lead_argv = list(mg["lead"]["argv"])
    effort_auto = bool(stage.get("effort_auto", False))
    if plan_map_result_path is not None:
        lead_argv = _patch_convert_argv_from_plan_map(
            lead_argv, plan_map_result_path, required=True, effort_auto=effort_auto
        )
    work_d = Path(mg["work_dir"])
    lead_ready = work_d / "lead.ready"
    lead_proc = _spawn_stage_subprocess(mod, lead_argv, extra_env={"CUDA_VISIBLE_DEVICES": str(mg["lead"]["gpu"])})
    worker_procs: list[subprocess.Popen] = []

    def _is_lead_ready() -> bool:
        if lead_ready.is_file():
            try:
                d = json.loads(lead_ready.read_text(encoding="utf-8"))
                if int(d.get("pid", -1)) == int(lead_proc.pid):
                    return True
            except (OSError, ValueError, TypeError):
                pass
        return False

    # Wait for this lead process's own lead.ready (never a stale state.json from a prior run!).
    try:
        t_start = time.monotonic()
        deadline = t_start + float(init_timeout_s)
        next_log = t_start + 60.0
        while not _is_lead_ready() and lead_proc.poll() is None and time.monotonic() < deadline:
            now = time.monotonic()
            if now >= next_log:
                print(
                    f"[fitq quantize] waiting for convert lead startup (pid {lead_proc.pid}, "
                    f"{now - t_start:.0f}s elapsed; hashing checkpoint shards)...",
                    flush=True,
                )
                next_log = now + 60.0
            time.sleep(0.25)
        if lead_proc.poll() is not None:
            return int(lead_proc.returncode)
        if not _is_lead_ready():
            print(
                f"[fitq quantize] convert lead (pid {lead_proc.pid}) did not signal ready within {init_timeout_s:.0f}s; aborting",
                file=sys.stderr,
            )
            _terminate_procs([lead_proc])
            return 1
        for wspec in mg["workers"]:
            w_argv = list(wspec["argv"])
            if plan_map_result_path is not None:
                w_argv = _patch_convert_argv_from_plan_map(
                    w_argv, plan_map_result_path, required=True, effort_auto=effort_auto
                )
            worker_procs.append(
                _spawn_stage_subprocess(mod, w_argv, extra_env={"CUDA_VISIBLE_DEVICES": str(wspec["gpu"])})
            )
        # Monitor lead + workers until lead finishes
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
        print(json.dumps(plan, indent=2))
        return 0
    try:
        _preflight_checks(plan, a)
        state_path, state = _init_or_resume_state(plan)
    except QuantizeError as e:
        print(f"fitq quantize: {e}", file=sys.stderr)
        return 2
    work_dir = Path(plan["work"])
    out_dir = Path(plan["out"])
    gpus = list(plan.get("gpus") or [])
    has_plan_map = any(s["name"] == "plan_map" for s in plan["stages"])
    has_ingest = any(s["name"] == "ingest" for s in plan["stages"])
    if auto_map_doc is not None and "auto_width_map" in plan and not has_plan_map:
        automap.write_width_map(auto_map_doc, Path(plan["auto_width_map"]["path"]))

    stages = plan["stages"]
    plan_map_result_path = work_dir / "plan_map_result.json"
    # Always pin single-GPU stages (e.g. single-GPU convert) to gpus[0] whenever --gpus is set.
    single_gpu_env = {"CUDA_VISIBLE_DEVICES": gpus[0]} if gpus else {}

    for idx, stage in enumerate(stages):
        sname = stage["name"]
        cur = (state.get("stages") or {}).get(sname) or {}
        if cur.get("state") == StageState.DONE.value:
            print(f"[fitq quantize] stage={sname} state=done (skipping)", flush=True)
            continue
        state.setdefault("stages", {})[sname] = {"state": StageState.RUNNING.value, "rc": None}
        _write_pipeline_state(state_path, state)
        print(f"[fitq quantize] stage={sname} module={stage['module']}", flush=True)

        if sname == "ingest":
            rc = _run_ingest_stage(stage)
        elif sname == "plan_map":
            rc = _run_plan_map_stage(stage)
        elif sname == "sensitivity" and "multi_gpu" in stage:
            rc = _run_parallel_shard_merge(stage)
        elif sname == "hout":
            # A1-P0-1 + A-P1-5: Persist resolved hout wave/shard execution plan on first run and reuse verbatim on resume!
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
                hout_env = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", **single_gpu_env}
                if "multi_gpu" in eff_stage:
                    rc = _run_parallel_shard_merge(
                        eff_stage,
                        extra_env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
                        keep_work=bool(plan.get("keep_work", False)),
                    )
                else:
                    rc = _run_stage_subprocess(eff_stage["module"], eff_stage["argv"], extra_env=hout_env)
            except QuantizeError as e:
                state["stages"][sname] = {"state": StageState.FAILED.value, "rc": 2}
                _write_pipeline_state(state_path, state)
                print(f"fitq quantize: {e}", file=sys.stderr)
                return 2
        elif sname == "convert":
            # Live-P1 + P1-3: Upfront free-disk check before a FRESH looped convert (skip on resume when state.json exists).
            req_loop_b = int(stage.get("looped_scratch_bytes") or 0)
            if req_loop_b > 0:
                c_argv_p = stage.get("argv") or []
                conv_work_p = (
                    Path(c_argv_p[c_argv_p.index("--work") + 1])
                    if ("--work" in c_argv_p and c_argv_p.index("--work") + 1 < len(c_argv_p))
                    else work_dir
                )
                if not (conv_work_p / "state.json").is_file():
                    free_b = _free_disk_bytes(conv_work_p)
                    if free_b is not None and req_loop_b > 0.95 * free_b:
                        msg = (
                            f"looped convert requires ~{req_loop_b / 1e9:.1f} GB scratch disk for work/loop + streams "
                            f"under {conv_work_p}, but only {free_b / 1e9:.1f} GB is free. "
                            f"Point --work to a larger filesystem or reduce --calib-rows."
                        )
                        state["stages"][sname] = {"state": StageState.FAILED.value, "rc": 2}
                        _write_pipeline_state(state_path, state)
                        print(f"fitq quantize: {msg}", file=sys.stderr)
                        return 2
            try:
                if "multi_gpu" in stage:
                    mg = stage["multi_gpu"]
                    if mg["mode"] in ("moe_lead_workers", "dense_lead_workers", "looped_moe_lead_workers"):
                        rc = _run_moe_lead_workers(stage, plan_map_result_path if has_plan_map else None)
                    else:
                        kind_lbl = "looped model" if mg["mode"] == "looped_single_gpu" else "dense model"
                        print(
                            f"[fitq quantize] {kind_lbl}: running convert on GPU {mg['gpus'][0]} "
                            f"(H_out & sensitivity used all {len(mg['all_gpus'])} GPUs)",
                            flush=True,
                        )
                        stage_argv = _patch_convert_argv_from_plan_map(
                            stage["argv"],
                            plan_map_result_path,
                            required=True,
                            effort_auto=bool(stage.get("effort_auto", False)),
                        ) if has_plan_map else stage["argv"]
                        rc = _run_stage_subprocess(stage["module"], stage_argv, extra_env={"CUDA_VISIBLE_DEVICES": str(mg["gpus"][0])})
                else:
                    stage_argv = _patch_convert_argv_from_plan_map(
                        stage["argv"],
                        plan_map_result_path,
                        required=True,
                        effort_auto=bool(stage.get("effort_auto", False)),
                    ) if has_plan_map else stage["argv"]
                    rc = _run_stage_subprocess(stage["module"], stage_argv, extra_env=dict(single_gpu_env) or None)
            except QuantizeError as e:
                state["stages"][sname] = {"state": StageState.FAILED.value, "rc": 2}
                _write_pipeline_state(state_path, state)
                print(f"fitq quantize: {e}", file=sys.stderr)
                return 2
        else:
            stage_argv = stage["argv"]
            stage_env = dict(single_gpu_env) if sname == "sensitivity" else None
            rc = _run_stage_subprocess(stage["module"], stage_argv, extra_env=stage_env or None)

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

    # P1-2 & P2-1 & A-P2: ONLY clean up work_dir AFTER verify has exited 0, --keep-work was NOT requested,
    # AND neither --out nor any input (--model/--text/--hout/--sensitivity) equals or lies inside --work!
    if not plan.get("keep_work", False) and work_dir.is_dir():
        protected_inputs: list[Path | str] = [plan["model"]]
        for raw_t in (a.text or ()):
            for _cat, src in text_ingest.parse_text_specs(raw_t):
                if not text_ingest.is_hf_dataset_spec(src):
                    protected_inputs.append(src)
        for opt_p in (a.hout, a.sensitivity, a.width_map):
            if opt_p:
                protected_inputs.append(opt_p)
        if a.coverage and a.coverage not in ("none", "auto") and Path(a.coverage).exists():
            protected_inputs.append(a.coverage)
        if a.model_settings and Path(a.model_settings).exists():
            protected_inputs.append(a.model_settings)
        if _is_safe_work_dir_to_delete(work_dir, out_dir, protected_paths=protected_inputs):
            shutil.rmtree(work_dir)
            print(f"[fitq quantize] cleaned up verified work dir {work_dir} (pass --keep-work to retain)", flush=True)
        else:
            print(
                f"[fitq quantize] warning: skipping work dir cleanup because --out or an input path "
                f"overlaps or lies inside --work ({work_dir})",
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
