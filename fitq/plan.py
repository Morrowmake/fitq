# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Header-only FITQ 2.0 quantization planner (``fitq plan``).

Inspects ONLY ``config.json`` and ``*.safetensors`` headers (no weights loaded, no GPU needed)
and previews output sizes, width mix, multi-GPU compatibility, and conversion resource needs.

Examples:
    fitq plan /path/to/model
    fitq plan /path/to/model --bpw 3.5
    fitq plan /path/to/model --size 14G --json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from fitq.budget import automap
from fitq.budget import memory as mem
from fitq.budget.solver import (
    build_automap_kwargs,
    validate_targeting_opts,
)
from fitq.cli_ux import (
    DEFAULT_FORMAT,
    compute_bitrate_menu,
    format_bitrate_menu,
    parse_size_gb,
)
from fitq.format.codes import parse_bits
from fitq.format.hadamard import DEFAULT_SHARDED_ROT_IN_MAX


class PlanError(ValueError):
    """Hard refusal for invalid ``fitq plan`` arguments or impossible targets."""


def _bits_arg(raw: str) -> int | float:
    try:
        return parse_bits(raw, snapshot="2.0")
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def add_targeting_arguments(
    p: argparse.ArgumentParser,
    *,
    hw_group: argparse._ArgumentGroup | None = None,
    opt_group: argparse._ArgumentGroup | None = None,
    adv_group: argparse._ArgumentGroup | None = None,
    show_all: bool = True,
) -> None:
    """Attach sizing, personalisation, and allocation flags shared by ``plan`` and ``convert``."""
    H = (lambda text: text) if show_all else (lambda _text: argparse.SUPPRESS)
    g_hw = hw_group if hw_group is not None else p.add_argument_group("Target Size")
    g_opt = opt_group if opt_group is not None else p.add_argument_group("Options")
    g_adv = adv_group if adv_group is not None else p.add_argument_group("Advanced")

    g_hw.add_argument("--bpw", type=float, default=None,
                      help="Target average bits per weight (0.5 to 8.0, e.g. 3.5)")
    g_hw.add_argument("--size", "--target-gb", dest="target_gb", default=None, metavar="GB",
                      help="Target GPU weight size in GB (e.g. 14G, 24GB)")

    g_opt.add_argument("--personalize", default=None, metavar="FILE",
                       help="Tailor bit allocation and calibration to your coding sessions or logs "
                            "(run 'fitq collect' first)")
    g_opt.add_argument("--fast-conversion", action="store_true",
                       help="Faster conversion: lighter 128x2 fused Fisher+H_out with 2-sided rounding & full 1x beams on MoE; 128-row H_out + half-width beams on Dense")
    g_opt.add_argument("--table", default=None, metavar="exact|int8|fq2..fq6",
                       type=lambda s: s.strip().lower(), choices=automap.valid_table_modes(DEFAULT_FORMAT),
                       help="Host-side lookup table storage (required in 'fitq convert' when model has a table, "
                            "e.g. PLE/Engram): exact | int8 | fq2..fq6")
    g_opt.add_argument("--drafter", "--mtp", dest="drafter", default="keep",
                       metavar="fq6|fq5|fq4|int8|exact|omit",
                       help="Built-in drafter (MTP/NextN/EAGLE) storage: fq6 (default) | fq5 | fq4 | int8 | exact | omit. "
                            "Models whose drafter FITQ can't calibrate take only exact (their default) or omit")
    g_opt.add_argument("--vision", default=automap.rules.VISION_DEFAULT,
                       metavar="fq6|fq5|fq4|int8|exact|omit",
                       help="Vision-tower storage on VLMs: fq6 (default) | fq5 | fq4 | int8 | exact | omit")

    g_adv.add_argument("--drafter-experts", "--mtp-experts", dest="drafter_experts", default=None,
                       metavar="CODE|int8",
                       help=H("Built-in drafter (MTP) routed-expert storage: fq0p5..fq6[:EFFORT] | int8 (default: follow --drafter)"))
    g_adv.add_argument("--bits", type=_bits_arg, default=None, metavar="BITS",
                       help=H("Uniform bit-width across all layers (e.g. 2, 2.5, 3, 3.5, 4, 5, 6)"))
    g_adv.add_argument("--max-expert-codes", dest="max_expert_codes_per_layer", type=int, default=None, metavar="{0,1,2,3}",
                       help=H("MoE allocator: max distinct routed-expert widths per layer (default: 3; 1=uniform, 0=unconstrained)"))
    g_adv.add_argument("--embedding", default="int8", metavar="int8|fq2..fq6|exact",
                       help=H("Token embedding storage: int8 (default) | fq2..fq6 | exact"))
    g_adv.add_argument("--single-node", action="store_true",
                       help=H("Allow wider input rotations for single-node serving (default stays multi-node TP safe)"))
    g_adv.add_argument("--sensitivity", default=None, metavar="DIR",
                       help=H("Precomputed sensitivity table directory (skips sensitivity pass)"))
    g_adv.add_argument("--sensitivity-method", choices=["auto", "fisher", "hybrid"], default="auto",
                       help=H("Sensitivity engine: auto (default), fisher, or hybrid (looped MoE)"))
    g_adv.add_argument("--model-settings", default=None, metavar="FILE",
                       help=H("Explicit model settings JSON path"))
    g_adv.add_argument("--role-widths", action="append", default=None, metavar="ROLE=W1,W2",
                       help=H("Restrict or pin widths per role (e.g. core=6,experts=4 or experts=fq3,fq4)"))
    g_adv.add_argument("--clean-dead", choices=["none", "zero", "empirical"], default="none",
                       help=H("Remove dead intermediate neurons of routed experts: none (default) | zero (exactly "
                              "inert by their weights) | empirical (also neurons with a small down column and the "
                              "smallest output shares on the calibration tokens; nothing is known about those "
                              "neurons on other text). An expert keeps whole 128-neuron blocks, at least one. Needs "
                              "the model weights. The target then applies to what is stored: --bpw is bits per "
                              "remaining weight (the output gets smaller by the removed weights), --size stays the "
                              "target for the GPU weight bytes (the freed bytes go to the remaining weights)"))
    g_adv.add_argument("--clean-dead-min-tokens", type=int, default=None, metavar="N",
                       help=H("--clean-dead empirical: routed tokens an expert needs before neurons are removed "
                              "from it by their output shares; an integer >= 1 (default 1)"))
    g_adv.add_argument("--clean-dead-weight-limit", type=float, default=None, metavar="T",
                       help=H("--clean-dead empirical: only neurons whose down column has a norm below T times the "
                              "90th percentile of their expert's down-column norms can be removed by their shares; "
                              "a finite number above 0 (default 0.1). It cannot be switched off: the shares alone "
                              "would remove neurons that never fired on the calibration tokens"))
    g_adv.add_argument("--clean-dead-epsilon", type=float, default=None, metavar="EPS",
                       help=H("--clean-dead empirical: per expert, remove the neurons with the smallest output shares "
                              "while they sum to at most EPS; 0 = only neurons that contributed exactly 0 in FP32 on "
                              "every calibration token; EPS bounds the output change on the calibration tokens only; "
                              "a finite number >= 0 (default 1e-3)"))


def _resolve_plan_hw(
    gpus_spec: str | None,
    device_spec: str | None = None,
) -> tuple[int, int | None, bool, int]:
    """Resolve planned ``(n_gpus, min_gpu_free_vram_bytes, unified_memory, stage_itemsize)`` without importing torch."""
    dev_lo = str(device_spec or "").strip().lower()
    if dev_lo == "cpu":
        return 1, None, False, mem.stage_itemsize("cpu")
    raw = str(gpus_spec or "auto").strip()
    named_dev = dev_lo if dev_lo not in ("", "auto") else ("cuda" if raw.lower() != "auto" else None)
    sel_ids: list[str] | None = None
    if raw and raw.lower() != "auto":
        sel_ids = [p.strip() for p in raw.split(",") if p.strip()]
    else:
        for env_k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
            if env_k in os.environ:
                ev = os.environ[env_k].strip()
                if not ev or ev in ("-1", "none", "NoDevFiles"):
                    return 1, None, False, mem.stage_itemsize(named_dev or "cpu")
                sel_ids = [p.strip() for p in ev.split(",") if p.strip()]
                break
    try:
        from fitq.probe import detect_best_device, probe_hardware

        hw = probe_hardware(target_path=".")
    except Exception:
        return max(1, len(sel_ids) if sel_ids else 1), None, False, mem.stage_itemsize(named_dev or "cuda")
    gpus = hw.get("gpus") or []
    is_unified = bool(hw.get("unified_memory"))
    if sel_ids:
        by_id = {str(g.get("id")): g for g in gpus}
        chosen = [by_id[gid] for gid in sel_ids if gid in by_id] or gpus[: len(sel_ids)]
        n_gpus = max(1, len(sel_ids))
    else:
        chosen = list(gpus)
        n_gpus = max(1, len(chosen))
    free_vals: list[float] = []
    for g in chosen:
        v = g.get("vram_free_gib")
        if not isinstance(v, (int, float)) or v <= 0:
            v = g.get("vram_total_gib")
        if isinstance(v, (int, float)) and v > 0:
            free_vals.append(float(v))
    free_b = int(min(free_vals) * float(mem.GIB)) if (free_vals and not is_unified) else None
    return n_gpus, free_b, is_unified, mem.stage_itemsize(named_dev or detect_best_device(probe=hw))


def _resolve_plan_n_gpus(gpus_spec: str | None) -> int:
    """Resolve planned GPU count without importing torch or allocating VRAM."""
    return _resolve_plan_hw(gpus_spec)[0]


def parse_targeting_options(a: argparse.Namespace) -> dict:
    """Parse and validate shared targeting options into normalized values."""
    try:
        target_gb_val = parse_size_gb(a.target_gb) if a.target_gb is not None else None
        role_widths = automap._parse_role_widths_20(getattr(a, "role_widths", None))
    except ValueError as e:
        raise PlanError(str(e)) from None

    single_node = bool(getattr(a, "single_node", False))
    rot_in_sharded_max = None if single_node else DEFAULT_SHARDED_ROT_IN_MAX
    eff_alloc = "sensitivity" if a.sensitivity is not None else "fast"

    from fitq.budget.modes import resolve_alloc_mode

    mode_res = resolve_alloc_mode(
        getattr(a, "personalize", None),
        max_expert_codes_per_layer=getattr(a, "max_expert_codes_per_layer", None),
        error_cls=PlanError,
    )

    from fitq.budget.inspect_model import (
        normalize_drafter_experts_mode, normalize_drafter_mode, normalize_embedding_mode,
        normalize_table_mode, normalize_vision_mode,
    )
    raw_drafter = getattr(a, "drafter", None)
    if raw_drafter is None:
        raw_drafter = getattr(a, "mtp", None)
    drafter_mode = normalize_drafter_mode(raw_drafter)
    raw_drafter_exp = getattr(a, "drafter_experts", None)
    if raw_drafter_exp is None:
        raw_drafter_exp = getattr(a, "mtp_experts", None)
    drafter_experts_mode = normalize_drafter_experts_mode(raw_drafter_exp)
    vision_mode = normalize_vision_mode(getattr(a, "vision", automap.rules.VISION_DEFAULT))
    embedding_mode = normalize_embedding_mode(getattr(a, "embedding", "int8"))
    table_mode = normalize_table_mode(getattr(a, "table", None))
    clean_dead_opts = _parse_clean_dead_options(a)

    n_gpus_hw, free_vram_b, is_unified_hw, itemsize_hw = _resolve_plan_hw(
        getattr(a, "gpus", None), getattr(a, "device", None),
    )
    raw_calib_rows = getattr(a, "calib_rows", None)
    return {
        "target_gb": target_gb_val,
        "bpw": a.bpw,
        "bits": a.bits,
        "max_expert_codes_per_layer": mode_res["max_expert_codes_per_layer"],
        "personalize": mode_res["personalize"],
        "expert_safe_floor": mode_res["expert_safe_floor"],
        "vision": vision_mode,
        "drafter": drafter_mode,
        "mtp": drafter_mode,
        **({"drafter_experts": drafter_experts_mode, "mtp_experts": drafter_experts_mode}
           if drafter_experts_mode is not None else {}),
        "embedding": embedding_mode,
        "table": table_mode,
        "tp_safe": 1,
        "rot_in_sharded_max": rot_in_sharded_max,
        "single_node": single_node,
        "alloc": eff_alloc,
        "sensitivity": a.sensitivity,
        "sensitivity_method": str(getattr(a, "sensitivity_method", "auto") or "auto"),
        "fmt": DEFAULT_FORMAT,
        "fast_conversion": bool(getattr(a, "fast_conversion", False)),
        "heal": bool(getattr(a, "heal", False)),
        "n_gpus": n_gpus_hw,
        **({"calib_rows": int(raw_calib_rows)} if raw_calib_rows is not None else {}),
        **({"gpu_free_vram_bytes": free_vram_b} if free_vram_b is not None else {}),
        **({"unified_memory": True} if is_unified_hw else {}),
        **({"itemsize": itemsize_hw} if itemsize_hw != 2 else {}),
        "model_settings": a.model_settings,
        "role_widths": {k: list(v) for k, v in sorted(role_widths.items())} if role_widths else None,
        **clean_dead_opts,
        **({"record_shares": True} if getattr(a, "record_shares", False) else {}),
    }


def _parse_clean_dead_options(a: argparse.Namespace) -> dict:
    """``--clean-dead*`` as option keys; empty when cleaning is off, so nothing downstream changes."""
    mode = str(getattr(a, "clean_dead", None) or "none")
    given = {f"--clean-dead-{k.replace('_', '-')}": getattr(a, f"clean_dead_{k}", None)
             for k in ("min_tokens", "epsilon", "weight_limit")}
    if mode != "empirical":
        named = [f for f, v in given.items() if v is not None]
        if named:
            raise PlanError(f"{', '.join(named)}: only with --clean-dead empirical")
        return {} if mode == "none" else {"clean_dead": mode}
    from fitq.convert.clean_dead import CleanDeadError, min_tokens, weight_limit   # needs torch: only when cleaning

    min_tok, eps, limit = given.values()
    for flag, check in (("--clean-dead-min-tokens", min_tokens), ("--clean-dead-weight-limit", weight_limit)):
        try:
            if given[flag] is not None:
                check(given[flag])
        except CleanDeadError as e:
            raise PlanError(f"{flag}: {e}") from None
    if eps is not None and not 0.0 <= float(eps) < float("inf"):
        raise PlanError(f"--clean-dead-epsilon {eps}: a finite number >= 0")
    return {
        "clean_dead": mode,
        **({"clean_dead_min_tokens": int(min_tok)} if min_tok is not None else {}),
        **({"clean_dead_epsilon": float(eps)} if eps is not None else {}),
        **({"clean_dead_weight_limit": limit} if limit is not None else {}),
    }


def attach_clean_dead_plan(model_dir: Path, opts: dict) -> None:
    """Put the kept expert widths of ``--clean-dead`` into ``opts`` for the allocator, from a scan of the weights.
    Does nothing when cleaning is off."""
    if not opts.get("clean_dead") or opts.get("clean_dead_plan") is not None:
        return
    from fitq.budget import clean_dead_plan as cd_plan
    from fitq.convert.clean_dead import CleanDeadError

    try:
        if not cd_plan.weights_present(model_dir):
            raise PlanError(
                "--clean-dead reads the routed-expert weights to find dead neurons, and only the headers of "
                f"{model_dir} are here; pass a local model directory with weights")
        plan = cd_plan.scan(
            model_dir, opts.get("model_settings"),
            log=lambda m: print(f"[fitq plan] {m}", file=sys.stderr, flush=True),
        )
        if opts["clean_dead"] == "empirical" and opts.get("sensitivity") is None:
            print("[fitq plan] --clean-dead empirical: sized from the weights alone; what the output shares remove "
                  "is known only after a sensitivity stage (--sensitivity DIR)", file=sys.stderr, flush=True)
    except (cd_plan.CleanDeadPlanError, CleanDeadError) as e:
        raise PlanError(f"--clean-dead: {e}") from None
    # The output shares of a sensitivity directory are applied to the per-neuron masks; without one the counts do.
    tighten = opts["clean_dead"] == "empirical" and opts.get("sensitivity") is not None
    opts["clean_dead_plan"] = plan if tighten else cd_plan.json_part(plan)


def _validate_plan_options(opts: dict) -> None:
    """Check local inputs before a Hub lookup or full --time-probe download."""
    validate_targeting_opts(opts, check_sensitivity_exists=True, error_cls=PlanError)
    if opts.get("personalize"):
        from fitq.budget.modes import hash_personal_data_source
        hash_personal_data_source(opts["personalize"], error_cls=PlanError)


def _validate_model_dir(model_path: Path) -> None:
    if not model_path.is_dir() or not (model_path / "config.json").is_file():
        raise PlanError(f"MODEL {model_path}: directory with config.json not found")


def compute_plan(model_dir: Path | str, opts: dict) -> dict:
    """Compute a complete header-only FITQ 2.0 plan dict (width_map + size/TP/conversion summary)."""
    model_path = Path(model_dir)
    _validate_plan_options(opts)
    _validate_model_dir(model_path)
    return _compute_plan(model_path, opts)


def _compute_plan(model_path: Path, opts: dict) -> dict:
    spec_count = sum(opts.get(k) is not None for k in ("target_gb", "bpw", "bits"))
    bpw = opts["bpw"]
    if spec_count == 0:
        from fitq.budget.preset_helpers import is_all_model_roles_pinned

        info_p = automap.inspect_model(model_path, model_settings=opts["model_settings"], fmt=DEFAULT_FORMAT)
        bpw = None if is_all_model_roles_pinned(info_p, opts.get("role_widths")) else 4.0
    try:
        gen = automap.generate(
            model_path,
            **build_automap_kwargs(
                opts,
                bpw=bpw,
                uniform_bits=opts["bits"],
                n_gpus=opts.get("n_gpus"),
                fused_hout=(True if opts.get("personalize") else None),
            ),
        )
    except (automap.AutoMapError, ValueError) as e:
        raise PlanError(str(e)) from None

    return {
        "format": "fitq-plan/1",
        "model": str(model_path),
        "uniform_bits": opts["bits"],
        "fast_conversion": bool(opts.get("fast_conversion", False)),
        **({"heal": True} if opts.get("heal") else {}),
        **({"personalize": opts["personalize"]} if opts.get("personalize") else {}),
        "summary": gen["summary"],
        "width_map": gen["width_map"],
    }


def format_plan_table(plan: dict) -> str:
    """Render a crisp, plain-English human-readable plan table."""
    s = plan["summary"]
    ce = s["conversion_resources"]

    arch_kind = "MoE" if s["is_moe"] else "Dense"
    vis_parts: list[str] = []
    if s["has_vision"]:
        vis_parts.append(
            f"{s['vision_disk_gb']:.2f} GB vision ({s['vision_mode']})"
            if s["vision_mode"] != "omit"
            else "vision omitted"
        )
    if s.get("has_mtp"):
        mtp_gb = float(s.get("mtp_disk_gb", 0.0))
        dft_m = s.get("drafter_mode") or s.get("mtp_mode") or "fq6"
        dft_exp_m = s.get("drafter_experts_mode") or s.get("mtp_experts_mode")
        dft_lbl = f"{dft_m}, experts={dft_exp_m}" if dft_exp_m else dft_m
        vis_parts.append(
            f"{mtp_gb:.2f} GB drafter ({dft_lbl})"
            if dft_m != "omit" and mtp_gb > 0.0
            else "drafter omitted"
        )
    vis_note = ("includes " + ", ".join(vis_parts)) if vis_parts else "text-only model"
    tp_str = ", ".join(f"TP={n}" for n in s["native_tp"])
    rwc = s.get("role_width_constraints") or {}
    rw_summary = s.get("role_widths") or {}
    trunk_roles_present = [r for r in rw_summary if r not in ("lm_head", "mixer", "ple_proj")]
    is_pinned_roles = bool(
        rwc
        and trunk_roles_present
        and all(r in rwc and len(rwc[r]) == 1 for r in trunk_roles_present)
    )
    will_solve_with_sens = bool(s.get("is_moe") or plan.get("personalize"))
    is_heuristic_preview = (
        s.get("allocation_source") == "heuristic_no_sensitivity"
        and plan.get("uniform_bits") is None
        and will_solve_with_sens
        and not is_pinned_roles
    )
    codes_str = (
        "solved per-layer during fitq convert (pass --sensitivity DIR to preview exact codes)"
        if is_heuristic_preview
        else ", ".join(f"{k} {v * 100:.1f}%" for k, v in s["code_shares"].items())
    )

    gpu_gb = float(s.get("gpu_weights_gb", s["disk_gb"]))
    host_tbl_gb = float(s.get("host_table_gb", 0.0))
    disp_bpw = float(s["final_bpw"]) if s.get("final_bpw") is not None else float(s["predicted_bpw"])
    lines = [
        f"FITQ 2.0 Quantization Plan ({arch_kind}, {s['n_layers']} layers, {s['total_params'] / 1e9:.2f}B params)",
        "=" * 74,
        f"  {'On-disk size (calculated):':30s} {s['disk_gb']:7.2f} GB  ({vis_note})",
        *(
            [
                f"  {'GPU weights / Host tables:':30s} {gpu_gb:7.2f} GB GPU + {host_tbl_gb:.2f} GB host tables "
                f"({'int8' if s.get('table_mode') == 'int8row' else s.get('table_mode', 'exact')})"
            ]
            if host_tbl_gb > 0.0
            else []
        ),
        f"  {'Average width:':30s} {disp_bpw:7.2f} bpw"
        + (" over stored weights" if s.get("clean_dead") else ""),
        *(
            [
                f"  {'  over original weights:':30s} {float(s['clean_dead']['bpw_original_weights']):7.2f} bpw  "
                f"(--clean-dead {s['clean_dead']['mode']}: {100.0 * float(s['clean_dead']['removed_expert_fraction']):.2f}% "
                f"of routed-expert weights removed"
                + {"structural_bound": "; sized from the weights alone, the most a conversion keeps",
                   "phase1_estimate": "; an estimate from the sensitivity stage's output shares, the package can be "
                                      "larger or smaller",
                   }.get(s["clean_dead"].get("priced_from"), "") + ")",
                f"  {'  routed experts:':30s} {float(s['clean_dead']['expert_bpw_stored_weights']):7.2f} bpw stored / "
                f"{float(s['clean_dead']['expert_bpw_original_weights']):.2f} bpw over original weights",
                f"  {'  routed-expert weights:':30s} {int(s['clean_dead']['expert_params_stored']):,d} stored of "
                f"{int(s['clean_dead']['expert_params_original']):,d} original "
                f"({int(s['clean_dead']['removed_params']):,d} removed; all mapped weights: "
                f"{int(s['clean_dead']['mapped_params_stored']):,d} of {int(s['clean_dead']['mapped_params_original']):,d})",
            ]
            if s.get("clean_dead")
            else []
        ),
        f"  {'Width breakdown:':30s} {codes_str}",
        *(
            [
                f"  {'Max expert codes / layer:':30s} {int(s['expert_codes_per_layer_max']):7d}  "
                + (
                    "(unconstrained)"
                    if s.get("max_expert_codes_per_layer") == 0
                    else (
                        f"(cap <= {int(s['max_expert_codes_per_layer'])})"
                        if s.get("max_expert_codes_per_layer") is not None
                        else "(default)"
                    )
                )
            ]
            if s.get("is_moe") and s.get("expert_codes_per_layer_max") is not None
            else []
        ),
        f"  {'Allocator:':30s} {s['alloc']} ({s['allocation_source']})"
        + (" / personalized" if plan.get("personalize") else "")
        + (" / fast-conversion" if plan.get("fast_conversion") else "")
        + (" / +0 B heal" if plan.get("heal") else ""),
    ]
    tp_mode = "--single-node (uncapped)" if s.get("rot_in_sharded_max") is None else f"default multi-node (cut rot_in<={s['rot_in_sharded_max']})"
    ratio_s = (
        f"  ({ce['estimated_scratch_ratio_orig']:.2f}x orig)"
        if ce.get("estimated_scratch_ratio_orig")
        else ""
    )
    est_seg = int(ce.get("estimated_hout_segment") or 1)
    min_vram = ce.get("min_gpu_vram_gib")
    if est_seg > 1 and isinstance(min_vram, (int, float)) and float(min_vram) < float(ce["estimated_gpu_vram_gib"]):
        vram_detail = f"(auto row-chunk={ce['recommended_row_chunk']}, segment={est_seg}; min ~{float(min_vram):.1f} GiB with --segment 1)"
    else:
        vram_detail = f"(auto row-chunk={ce['recommended_row_chunk']}, segment={ce['recommended_segment']})"
    res_lines = (
        [
            f"  {'  Unified RAM (shared):':30s} ~{ce['estimated_unified_ram_gib']:.1f} GiB  "
            f"(auto row-chunk={ce['recommended_row_chunk']}, segment={ce['recommended_segment']})",
        ]
        if ce.get("unified_memory") and ce.get("estimated_unified_ram_gib") is not None
        else [
            f"  {'  Host RAM:':30s} ~{ce['estimated_host_ram_gib']:.1f} GiB",
            f"  {'  Peak GPU VRAM:':30s} ~{ce['estimated_gpu_vram_gib']:.1f} GiB  {vram_detail}",
        ]
    )
    lines.extend([
        "-" * 74,
        f"  {'Native TP compatibility:':30s} {tp_str}  ({tp_mode})",
        f"  {'Active read / token (1u / 8u):':30s} {s['active_read_gb_1u']:.2f} GB / {s['active_read_gb_8u']:.2f} GB",
        "-" * 74,
        "  Estimated conversion-time resources (calculated):",
        *res_lines,
        f"  {'  Transient scratch disk:':30s} ~{ce['estimated_scratch_disk_gb']:.1f} GB{ratio_s}",
        "=" * 74,
    ])
    return "\n".join(lines)


class _PlanArgumentParser(argparse.ArgumentParser):
    """Support positional ``fitq plan MODEL`` alongside ``--model`` and ``--help-all``."""

    def parse_args(self, args=None, namespace=None):
        raw = list(sys.argv[1:] if args is None else args)
        if "--help-all" in raw:
            parser(show_all=True).print_help()
            self.exit(0)
        ns = super().parse_args(raw, namespace)
        pos = getattr(ns, "model_pos", None)
        opt = getattr(ns, "model", None)
        if pos and opt and pos != opt:
            self.error(f"model specified twice: positional {pos!r} and --model {opt!r}")
        resolved = opt or pos
        if not resolved:
            self.error("MODEL is required (e.g. fitq plan /path/to/model)")
        ns.model = resolved
        return ns


def parser(*, show_all: bool = False) -> argparse.ArgumentParser:
    H = (lambda text: text) if show_all else (lambda _text: argparse.SUPPRESS)
    p = _PlanArgumentParser(
        prog="fitq plan",
        description="Preview FITQ 2.0 sizes, width mix, and conversion time without loading weights or a GPU.",
        epilog=(None if show_all else "Run 'fitq plan --help-all' for advanced flags."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    g_core = p.add_argument_group("Everyday Options")
    g_core.add_argument("model_pos", nargs="?", default=None, metavar="MODEL",
                        help="Local Hugging Face model directory or Hub repo ID (e.g. Qwen/Qwen3-8B)")
    p.add_argument("--model", default=None, help=argparse.SUPPRESS)
    g_adv = p.add_argument_group("Advanced")
    add_targeting_arguments(p, hw_group=g_core, opt_group=g_core, adv_group=g_adv, show_all=show_all)
    g_core.add_argument("--time-probe", action="store_true",
                        help="Run a quick real-hardware timing probe (~1-2 min) to estimate stage-by-stage runtime")
    g_core.add_argument("--heal", action="store_true",
                        help="Include optional +0 B accuracy healing in the --time-probe ETA")
    g_core.add_argument("--calib", dest="text", action="append", default=None, metavar="FILE",
                        help="Custom calibration data for --time-probe (default: bundled 7-domain pack)")
    g_core.add_argument("--gpus", default="auto", metavar="auto|IDS",
                        help="GPUs to plan/probe for: auto (default: all visible GPUs) or comma-separated IDs (e.g. 0,1)")
    g_core.add_argument("--json", action="store_true", dest="as_json", help="Emit full plan as JSON")
    g_core.add_argument("--help-all", action="store_true", help=argparse.SUPPRESS)
    g_adv.add_argument("--time-probe-rows", type=int, default=4, metavar="N",
                       help=H("Calibration rows used by --time-probe (default: 4)"))
    g_adv.add_argument("--starts", type=int, default=None, choices=[1, 2, 4],
                       help=H("Cyclic multi-start count for convert / --time-probe (default: 1)"))
    g_adv.add_argument("--device", default="auto",
                       help=H("Compute device for --time-probe: auto (default), cuda, mps, or cpu"))
    g_adv.add_argument("--seq-len", default="2048", metavar="auto|N",
                       help=H("Calibration sequence length for --time-probe (default: 2048)"))
    g_adv.add_argument("--calib-rows", type=int, default=None,
                       help=H("Target base calibration rows for --time-probe ETA scaling (default: auto)"))
    g_adv.add_argument("--trust-remote-code", action="store_true",
                       help=H("Allow custom HF model/tokenizer code during --time-probe"))
    g_adv.add_argument("--write-map", default=None, metavar="FILE",
                       help=H("Write the planned width-map JSON to FILE"))
    return p


def _fetch_hf_headers_only(repo_id: str) -> Path:
    """Fetch ONLY config.json + safetensors header metadata for a Hugging Face Hub repo (zero weight shards)."""
    try:
        from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    except ImportError as e:
        raise PlanError(
            f"--model {repo_id!r}: local directory not found and huggingface_hub is not installed "
            f"(pip install huggingface_hub or pass a local model directory)"
        ) from e

    # Fast path: if the full checkpoint is already cached locally, use it with zero network I/O
    try:
        cached = snapshot_download(repo_id=repo_id, local_files_only=True)
        cp = Path(cached)
        idx_p = cp / "model.safetensors.index.json"
        if idx_p.is_file():
            wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map") or {}
            shard_names = set(wmap.values())
            has_shards = bool(shard_names) and all((cp / s).is_file() for s in shard_names)
        else:
            has_shards = any(cp.glob("*.safetensors"))
        if (cp / "config.json").is_file() and has_shards:
            return cp
    except Exception:
        pass

    cache_root = Path(os.environ.get("FITQ_CACHE_DIR") or (Path.home() / ".cache" / "fitq")) / "hub_headers"
    safe_name = repo_id.replace("/", "__")
    out_dir = cache_root / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)
    def _atomic_write_bytes(target: Path, data: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    try:
        api = HfApi()
        cfg_local = hf_hub_download(repo_id=repo_id, filename="config.json")
        _atomic_write_bytes(out_dir / "config.json", Path(cfg_local).read_bytes())
        files = set(api.list_repo_files(repo_id=repo_id))
        if "model.safetensors.index.json" in files:
            idx_local = hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json")
            idx_bytes = Path(idx_local).read_bytes()
            _atomic_write_bytes(out_dir / "model.safetensors.index.json", idx_bytes)
            wmap = json.loads(idx_bytes.decode("utf-8")).get("weight_map") or {}
            shard_names = sorted(set(wmap.values()))
        else:
            shard_names = sorted(f for f in files if f.endswith(".safetensors"))
        if not shard_names:
            raise PlanError(f"--model {repo_id!r}: no *.safetensors files found in Hub repository")

        import struct
        import urllib.request
        from huggingface_hub import hf_hub_url
        from huggingface_hub.utils import build_hf_headers

        headers_base = build_hf_headers()
        for sname in shard_names:
            dst = out_dir / sname
            if dst.is_file():
                sz = dst.stat().st_size
                if sz >= 16:
                    try:
                        with open(dst, "rb") as fh:
                            cached_len = struct.unpack("<Q", fh.read(8))[0]
                        if cached_len > 0 and sz == 8 + cached_len:
                            continue
                    except (OSError, struct.error):
                        pass
            dst.parent.mkdir(parents=True, exist_ok=True)
            url = hf_hub_url(repo_id=repo_id, filename=sname)
            req_len = urllib.request.Request(url, headers={**headers_base, "Range": "bytes=0-7"})
            with urllib.request.urlopen(req_len, timeout=30) as r0:
                raw8 = r0.read(8)
            if len(raw8) < 8:
                raise PlanError(f"--model {repo_id!r}: truncated header length for {sname}")
            hdr_len = struct.unpack("<Q", raw8)[0]
            if hdr_len <= 0 or hdr_len > 256 * 1024 * 1024:
                raise PlanError(f"--model {repo_id!r}: invalid safetensors header length {hdr_len} for {sname}")
            req_hdr = urllib.request.Request(url, headers={**headers_base, "Range": f"bytes=8-{7 + hdr_len}"})
            with urllib.request.urlopen(req_hdr, timeout=60) as r1:
                hdr_bytes = r1.read(hdr_len)
            if len(hdr_bytes) != hdr_len:
                raise PlanError(f"--model {repo_id!r}: short read on header for {sname} ({len(hdr_bytes)} != {hdr_len})")
            _atomic_write_bytes(dst, raw8 + hdr_bytes)
        return out_dir
    except PlanError:
        raise
    except Exception as e:
        raise PlanError(f"--model {repo_id!r}: failed to fetch Hub headers: {e}") from None


def resolve_model_dir(model_spec: str | Path, *, headers_only: bool = False) -> Path:
    """Resolve a local model directory OR a Hugging Face Hub ``org/model`` repo ID."""
    raw = str(model_spec).strip()
    p = Path(raw)
    if p.is_dir():
        return p
    is_hub_id = (
        not raw.startswith(("/", ".", "~"))
        and raw.count("/") == 1
        and all(part and not part.startswith(".") for part in raw.split("/"))
    )
    if is_hub_id:
        if headers_only:
            return _fetch_hf_headers_only(raw)
        try:
            from huggingface_hub import snapshot_download
            local = snapshot_download(repo_id=raw)
            return Path(local)
        except Exception as e:
            raise PlanError(f"--model {raw!r}: failed to download from Hugging Face Hub: {e}") from None
    return p


def _linear_attention_advisory(model_dir: Path, model_settings: str | None) -> str | None:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    st = None
    try:
        from fitq.convert.settings import for_model
        st = for_model(model_dir, model_settings)
    except Exception:
        pass
    return mem.linear_attention_dependency_warning(st, cfg)


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        opts = parse_targeting_options(a)
        _validate_plan_options(opts)
        model_dir = resolve_model_dir(a.model, headers_only=not bool(getattr(a, "time_probe", False)))
        _validate_model_dir(model_dir)
        attach_clean_dead_plan(model_dir, opts)
        no_target = all(opts.get(k) is None for k in ("target_gb", "bpw", "bits"))
        all_pinned = False
        if no_target and opts.get("role_widths"):
            from fitq.budget.preset_helpers import is_all_model_roles_pinned

            info_p = automap.inspect_model(model_dir, model_settings=opts["model_settings"], fmt=DEFAULT_FORMAT)
            all_pinned = is_all_model_roles_pinned(info_p, opts.get("role_widths"))
        if no_target and not a.write_map and not all_pinned and not bool(getattr(a, "time_probe", False)):
            bmenu = compute_bitrate_menu(model_dir, opts)
            if a.as_json:
                print(json.dumps(bmenu, indent=2))
            else:
                print(format_bitrate_menu(bmenu))
            if (la_warn := _linear_attention_advisory(model_dir, opts["model_settings"])):
                print(f"[fitq plan] {la_warn}", file=sys.stderr, flush=True)
            return 0
        plan = _compute_plan(model_dir, opts)
        if a.write_map:
            automap.write_width_map(plan["width_map"], Path(a.write_map))
        if bool(getattr(a, "time_probe", False)):
            from fitq.budget.time_probe import TimeProbeError, format_time_probe_table, run_time_probe

            try:
                probe_res = run_time_probe(
                    model_dir,
                    opts,
                    plan=plan,
                    probe_rows=int(getattr(a, "time_probe_rows", 4)),
                    gpus_spec=getattr(a, "gpus", "auto"),
                    device=str(getattr(a, "device", "auto") or "auto"),
                    calib_specs=getattr(a, "text", None),
                    starts=getattr(a, "starts", None),
                    heal=bool(getattr(a, "heal", False)),
                    seq_len=getattr(a, "seq_len", "2048"),
                    calib_rows=getattr(a, "calib_rows", None),
                    trust_remote_code=bool(getattr(a, "trust_remote_code", False)),
                )
            except TimeProbeError as e:
                raise PlanError(str(e)) from None
            if a.as_json:
                print(json.dumps(probe_res, indent=2))
            else:
                print(format_plan_table(plan))
                print()
                print(format_time_probe_table(probe_res))
            if (la_warn := _linear_attention_advisory(model_dir, opts["model_settings"])):
                print(f"[fitq plan] {la_warn}", file=sys.stderr, flush=True)
            return 0
    except (PlanError, automap.AutoMapError, OSError) as e:
        print(f"fitq plan: {e}", file=sys.stderr)
        return 2
    if a.as_json:
        print(json.dumps(plan, indent=2))
    else:
        print(format_plan_table(plan))
    if (la_warn := _linear_attention_advisory(model_dir, opts["model_settings"])):
        print(f"[fitq plan] {la_warn}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
