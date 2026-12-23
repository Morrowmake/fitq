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
    *,
    model_dir: Path,
    layer0_out_dir: Path,
    probe_calib_dir: Path,
    info: dict[str, Any],
    width_map: dict[str, Any] | None,
    uniform_bits: int | float | None,
    probe_device: str,
    n_gpus: int,
    n_layers: int,
    n_apps: int,
    seq_len: int,
    has_personal: bool,
    trust_remote_code: bool,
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

            # 1) Teacher-pass forward throughput on unquantized Layer 0
            raw0 = arch.read_layer(0, read_pool)
            layer0_orig = arch.build_layer(0, raw=raw0)
            del raw0
            layer0_orig.eval()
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

            # 2) Quantized Layer-0 forward+backward (2 steps) + val forward in exact weight_mode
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
    eff_gpus = max(1, int(n_gpus))
    teacher_gpu_eff = (1.0 + 0.90 * float(eff_gpus - 1)) if eff_gpus > 1 else 1.0
    teacher_rows = heal_cfg.train_rows + heal_cfg.val_rows + (heal_cfg.guard_rows if has_personal else 0)
    teacher_est_s = teacher_s_per_row_layer * float(n_apps) * float(teacher_rows) / teacher_gpu_eff

    f_ckpt = float(vplan["n_checkpointed_layers"]) / float(max(1, n_layers))
    c0_f = 1.0 if ckpt_l0 else 0.0
    ckpt_adj = (1.0 + 0.35 * f_ckpt) / (1.0 + 0.35 * c0_f)
    train_step_est_s = (
        step_layer0_s * float(n_apps) * (float(local_batch_rows) / float(max(1, micro_bs_probe))) * ckpt_adj
    )
    train_est_s = train_step_est_s * float(heal_cfg.steps)

    val_passes = 1 + max(1, heal_cfg.steps // max(1, heal_cfg.eval_every)) + len(heal_cfg.alpha_candidates)
    val_total_rows = heal_cfg.val_rows + (heal_cfg.guard_rows if has_personal else 0)
    val_est_s = (
        (val_fwd_layer0_s / float(max(1, micro_bs_probe)))
        * float(n_apps)
        * float(val_total_rows)
        * float(val_passes)
        / teacher_gpu_eff
    )

    estimated_s = max(0.01, teacher_est_s + train_est_s + val_est_s)
    scale_factor = estimated_s / max(1e-6, measured_probe_s)
    vplan_clean = {k: v for k, v in vplan.items() if k != "ckpt_mask"}
    stage_rec = {
        "name": "heal",
        "active": True,
        "measured_probe_s": round(measured_probe_s, 3),
        "scale_factor": round(scale_factor, 3),
        "estimated_s": round(estimated_s, 2),
        "low_s": round(estimated_s * 0.80, 2),
        "high_s": round(estimated_s * 1.25, 2),
        "mode": weight_mode,
        "notes": (
            f"mode={weight_mode}, q={vplan['q_bytes_gib']:.2f} GiB, est_vram={vplan['est_vram_gib']:.1f} GiB, "
            f"micro_bs={vplan['micro_bs']}, ckpt={vplan['n_checkpointed_layers']}/{vplan['n_layers']}L; "
            f"L0 step={step_layer0_s:.3f}s -> {heal_cfg.steps} steps (~{format_duration(train_est_s)}) + "
            f"teacher {teacher_rows}r (~{format_duration(teacher_est_s)}) + val (~{format_duration(val_est_s)})"
        ),
        "breakdown_s": {
            "teacher_s": round(teacher_est_s, 2),
            "train_s": round(train_est_s, 2),
            "val_s": round(val_est_s, 2),
            "layer0_step_s": round(step_layer0_s, 4),
            "layer0_teacher_row_s": round(teacher_s_per_row_layer, 4),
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
        gen_sens = stage_map.get("sensitivity")
        pers_sens = stage_map.get("sensitivity_personal")
        sens_active = (gen_sens is not None) or (pers_sens is not None)
        if sens_active:
            ref_stage = gen_sens if gen_sens is not None else pers_sens
            assert ref_stage is not None
            target_sens_rows = _parse_int_flag(ref_stage["argv"], "--max-rows", 256) or 256
            target_sens_probes = _parse_int_flag(ref_stage["argv"], "--probes", 4) or 4
            n_sens_passes = (1 if gen_sens is not None else 0) + (1 if pers_sens is not None else 0)
            probe_sens_dir = scratch_dir / "probe_sens"
            probe_sens_probes = 2
            sens_argv = [
                "--model", str(model_path),
                "--text", str(probe_calib_dir),
                "--out", str(probe_sens_dir),
                "--device", probe_device,
                "--format", DEFAULT_FORMAT,
                "--max-rows", str(actual_probe_rows),
                "--max-tokens", str(eff_seq_len),
                "--probes", str(probe_sens_probes),
            ]
            if opts.get("single_node"):
                sens_argv.append("--single-node")
            if opts.get("model_settings"):
                sens_argv += ["--model-settings", str(opts["model_settings"])]
            log(f"2/5 timing sensitivity ({actual_probe_rows} rows x {probe_sens_probes} probes on {probe_device})...")
            t_sens_s, out_s, err_s = _run_probe_subprocess(
                "fitq.budget.fisher_sens",
                sens_argv,
                stage_name="sensitivity",
                extra_env={**base_sub_env, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
            )
            w_s, h_s = _extract_advisories(out_s + "\n" + err_s, stage_name="sensitivity")
            warnings_all.extend(w_s)
            obs_hints.update(h_s)

            row_scale = float(target_sens_rows) / float(max(1, actual_probe_rows))
            probe_scale = (1.0 + 1.5 * float(target_sens_probes)) / (1.0 + 1.5 * float(probe_sens_probes))
            gpu_eff = (1.0 + 0.88 * float(n_gpus - 1)) if n_gpus > 1 else 1.0
            hybrid_mult = 1.15 if q_plan.get("sensitivity_method") == "hybrid" else 1.0
            sens_scale = row_scale * probe_scale * float(n_sens_passes) * hybrid_mult / gpu_eff
            sens_est = t_sens_s * sens_scale
            sens_mode = (
                f"{q_plan.get('sensitivity_method', 'fisher')} ({target_sens_rows}x{target_sens_probes}"
                + (f" x{n_sens_passes} gen+pers" if n_sens_passes > 1 else "")
                + (f", {n_gpus} GPUs" if n_gpus > 1 else "")
                + ")"
            )
            stages_out.append({
                "name": "sensitivity",
                "active": True,
                "measured_probe_s": round(t_sens_s, 3),
                "scale_factor": round(sens_scale, 3),
                "estimated_s": round(sens_est, 2),
                "low_s": round(sens_est * 0.80, 2),
                "high_s": round(sens_est * 1.25, 2),
                "mode": sens_mode,
                "notes": (
                    f"probed {actual_probe_rows}r x P={probe_sens_probes} -> "
                    f"{target_sens_rows}r x P={target_sens_probes}"
                    + (" (+ personal pass)" if n_sens_passes > 1 else "")
                    + (f" sharded/{n_gpus} GPUs" if n_gpus > 1 else "")
                ),
            })
        else:
            stages_out.append({
                "name": "sensitivity",
                "active": False,
                "measured_probe_s": 0.0,
                "scale_factor": 0.0,
                "estimated_s": 0.0,
                "low_s": 0.0,
                "high_s": 0.0,
                "mode": "skipped",
                "notes": "skipped (structural/direct allocation, pinned roles, or precomputed --sensitivity)",
            })

        # ------------------------------------------------------------------
        # Stage 3: Two-sided H_out (only if active; skipped on MoE --fast-conversion)
        # ------------------------------------------------------------------
        hout_stage = stage_map.get("hout")
        hout_active = hout_stage is not None
        probe_hout_dir = scratch_dir / "probe_hout"
        probe_hout_rows = actual_probe_rows
        if hout_active:
            assert hout_stage is not None
            target_hout_rows = _parse_int_flag(hout_stage["argv"], "--rows")
            if target_hout_rows is None:
                if "ingest" in stage_map:
                    target_hout_rows = int(stage_map["ingest"]["config"].get("rows") or actual_probe_rows)
                else:
                    target_hout_rows = int(calib_meta.get("source_rows") or actual_probe_rows)
            # Bound large 16L+ models cleanly to <=2 rows so H_out probe stays fast (~15-30s)
            probe_hout_rows = min(actual_probe_rows, 2 if n_layers > 16 else actual_probe_rows)
            hout_argv = [
                "--model", str(model_path),
                "--text", str(probe_calib_dir),
                "--out", str(probe_hout_dir),
                "--device", probe_device,
                "--threads", str(int(threads)),
                "--experts", "off",
                "--sums", "split",
                "--row-chunk", "auto",
                "--segment", "1",
                "--max-minutes", "0",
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
                "fitq.convert.hout",
                hout_argv,
                stage_name="hout",
                extra_env={**base_sub_env, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
            )
            w_h, h_h = _extract_advisories(out_h + "\n" + err_h, stage_name="hout")
            warnings_all.extend(w_h)
            obs_hints.update(h_h)

            hout_row_scale = float(target_hout_rows) / float(max(1, probe_hout_rows))
            hout_gpu_eff = (1.0 + 0.88 * float(n_gpus - 1)) if n_gpus > 1 else 1.0
            hout_scale = hout_row_scale / hout_gpu_eff
            hout_est = t_hout_s * hout_scale
            stages_out.append({
                "name": "hout",
                "active": True,
                "measured_probe_s": round(t_hout_s, 3),
                "scale_factor": round(hout_scale, 3),
                "estimated_s": round(hout_est, 2),
                "low_s": round(hout_est * 0.80, 2),
                "high_s": round(hout_est * 1.25, 2),
                "mode": f"twosided split ({target_hout_rows} rows" + (f", {n_gpus} GPUs" if n_gpus > 1 else "") + ")",
                "notes": (
                    f"probed {probe_hout_rows}r x {n_layers}L -> target {target_hout_rows}r"
                    + (f" sharded/{n_gpus} GPUs" if n_gpus > 1 else "")
                ),
            })
        else:
            skip_reason = (
                "skipped (MoE --fast-conversion uses one-sided rounding)"
                if (is_moe and fast_conv)
                else "skipped (one-sided rounding or precomputed --hout)"
            )
            stages_out.append({
                "name": "hout",
                "active": False,
                "measured_probe_s": 0.0,
                "scale_factor": 0.0,
                "estimated_s": 0.0,
                "low_s": 0.0,
                "high_s": 0.0,
                "mode": "skipped",
                "notes": skip_reason,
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
            # FITQ 2.0 trellis kernels run on CUDA/ROCm/MPS only; on CPU-only probes, run real
            # Layer 0 capture + FP64 Cholesky + two/one-sided rounding using plain8 while preserving
            # every "exact" pin (e.g. tiny shared_expert_gate) from the planned width-map.
            orig_wm = _parse_str_flag(conv_argv, "--width-map")
            conv_argv = _strip_flags(
                conv_argv,
                val_flags=("--width-map", "--effort", "--code", "--role-code", "--starts"),
                bool_flags=("--allow-split-groups",),
            )
            conv_argv += ["--starts", "1"]
            if orig_wm and Path(orig_wm).is_file():
                wm_doc = json.loads(Path(orig_wm).read_text(encoding="utf-8"))
                wm_groups = {
                    k: ("exact" if str(v).strip().lower() == "exact" else "8")
                    for k, v in (wm_doc.get("groups") or {}).items()
                }
                cpu_wm = dict(wm_doc, groups=wm_groups)
                cpu_wm_path = scratch_dir / "cpu_plain8_width_map.json"
                automap.write_width_map(cpu_wm, cpu_wm_path)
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
            if hout_active:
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
            "fitq.convert.driver",
            conv_argv,
            stage_name="convert",
            extra_env={**base_sub_env, "FITQ_CONV_PROF": "1"},
        )
        w_c, h_c = _extract_advisories(out_c + "\n" + err_c, stage_name="convert")
        warnings_all.extend(w_c)
        obs_hints.update(h_c)

        # Read exact per-section timings from FITQ_CONV_PROF=1 dump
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

        cap_s = _psec("capture.base") + _psec("capture.hessians")
        dense_round_s = _psec("dense.prep") + _psec("dense.round_items")
        expert_round_s = _psec("experts.tap") + _psec("experts.hessians") + _psec("experts.prep") + _psec("experts.round_items")
        quant_layer_s = _psec("lead.quantise_layer")
        round_s = max(dense_round_s + expert_round_s, quant_layer_s)

        if "ingest" in stage_map:
            ing_c = stage_map["ingest"]["config"]
            target_base_r = int(ing_c.get("rows") or actual_probe_rows)
            target_cov_r = int(ing_c.get("extra_coverage_rows") or 0)
            target_long_r = int(ing_c.get("long_rows") or 0)
            target_long_s = int(ing_c.get("long_seq_len") or eff_seq_len)
        else:
            target_base_r = int(calib_meta.get("source_rows") or actual_probe_rows)
            target_cov_r = 0
            target_long_r = 0
            target_long_s = eff_seq_len
        target_cap_rows = float(target_base_r) + 0.5 * float(target_cov_r) + float(target_long_r) * (float(target_long_s) / float(max(1, eff_seq_len)))

        looped_dense_1gpu = bool(is_looped and not is_moe)
        if n_gpus > 1 and not looped_dense_1gpu:
            cap_gpu_eff = 1.0 + 0.85 * float(n_gpus - 1)
            round_gpu_eff = (1.0 + 0.82 * float(n_gpus - 1)) if is_moe else (1.0 + 0.65 * float(n_gpus - 1))
        else:
            cap_gpu_eff = 1.0
            round_gpu_eff = 1.0

        assembly_io_s = (predicted_disk_gb / 0.80) if predicted_disk_gb >= 0.05 else 0.0
        if cap_s + round_s > 1e-6:
            other_s = max(0.0, t_conv_s - cap_s - round_s)
            cap_est_s = cap_s * (target_cap_rows / float(max(1, convert_probe_rows))) * float(n_apps) / cap_gpu_eff
            round_est_s = round_s * float(n_layers) / round_gpu_eff
            conv_est = cap_est_s + round_est_s + other_s + assembly_io_s
            conv_scale = conv_est / max(1e-6, t_conv_s)
        else:
            cap_est_s = 0.0
            round_est_s = t_conv_s * float(n_layers) / round_gpu_eff
            conv_est = round_est_s + assembly_io_s
            conv_scale = conv_est / max(1e-6, t_conv_s)

        cholesky_lbl = _resolve_cholesky_label(probe_info, probe_device, obs_hints)
        effort_lbl = str(q_plan.get("effort") or "1x")
        stages_out.append({
            "name": "convert",
            "active": True,
            "measured_probe_s": round(t_conv_s, 3),
            "scale_factor": round(conv_scale, 3),
            "estimated_s": round(conv_est, 2),
            "low_s": round(conv_est * 0.82, 2),
            "high_s": round(conv_est * 1.25, 2),
            "mode": f"{rounding_mode}, effort={effort_lbl}, starts={q_plan['starts']}, chol={cholesky_lbl}",
            "notes": (
                f"L0={t_conv_s:.2f}s (cap={cap_s:.2f}s, dense={dense_round_s:.2f}s, exp={expert_round_s:.2f}s) "
                f"-> {n_layers}L" + (f"/{n_gpus} GPUs" if n_gpus > 1 else "")
                + (f" + {assembly_io_s:.1f}s shard I/O" if assembly_io_s > 0.0 else "")
            ),
            "breakdown_s": {
                "layer0_capture_s": round(cap_s, 3),
                "layer0_dense_round_s": round(dense_round_s, 3),
                "layer0_expert_round_s": round(expert_round_s, 3),
                "projected_capture_s": round(cap_est_s, 2),
                "projected_round_s": round(round_est_s, 2),
                "assembly_io_s": round(assembly_io_s, 2),
            },
        })

        # ------------------------------------------------------------------
        # Stage 5: +0 B Healing (ONLY when --heal is passed)
        # ------------------------------------------------------------------
        if heal:
            log(f"5/5 timing +0 B heal probe (Layer 0 teacher + 2 steps on {probe_device})...")
            heal_stage_rec, heal_vram_plan, w_heal = _benchmark_heal_stage(
                model_dir=model_path,
                layer0_out_dir=layer0_out_dir,
                probe_calib_dir=probe_calib_dir,
                info=info,
                width_map=base_plan.get("width_map"),
                uniform_bits=opts.get("bits"),
                probe_device=probe_device,
                n_gpus=n_gpus,
                n_layers=n_layers,
                n_apps=n_apps,
                seq_len=eff_seq_len,
                has_personal=bool(opts.get("personalize")),
                trust_remote_code=trust_remote_code,
            )
            warnings_all.extend(w_heal)
            stages_out.append(heal_stage_rec)
        else:
            stages_out.append({
                "name": "heal",
                "active": False,
                "measured_probe_s": 0.0,
                "scale_factor": 0.0,
                "estimated_s": 0.0,
                "low_s": 0.0,
                "high_s": 0.0,
                "mode": "skipped",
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
