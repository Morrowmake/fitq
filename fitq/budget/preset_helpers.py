# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Cohesive preset, role-width shorthand, Smart MoE stage, and multi-GPU ``verify_lowbit`` helpers.

Extracted cleanly out of ``fitq/quantize.py``, ``fitq/budget/automap.py``, and ``fitq/budget/rules.py``
to keep every orchestration module well below the 2,050-line anti-sprawl ceiling.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
from typing import Any

from fitq.budget import rules
from fitq.budget.smart_moe import SMART_MOE_BALANCED_MIN_BPW
from fitq.convert.runtime.atomic import atomic_write_json

CORE_ROLES: tuple[str, ...] = ("attn", "linear_attn", "shared", "mlp")

# Split comma-separated ROLE=W1,W2 pairs ONLY before a new `<role>=` token so multi-width sets
# like `experts=fq3,fq4,attn=fq6,8` parse without ambiguity.
_ROLE_PAIR_SPLIT_RE = re.compile(r",(?=\s*[^,=]+=)")


def split_role_width_specs(
    specs: list[str] | tuple[str, ...] | dict[str, tuple[str, ...] | list[str]] | None,
) -> list[tuple[str, list[str]]]:
    """Parse raw ``--role-widths`` list or dict into ``[(role_lower, [width_tok, ...]), ...]``."""
    if not specs:
        return []
    raw_items: list[tuple[str, list[str]]] = []
    if isinstance(specs, dict):
        for k, v in specs.items():
            role = str(k).strip().lower()
            toks = (
                [str(t).strip() for t in v if str(t).strip()]
                if isinstance(v, (list, tuple, set))
                else [t.strip() for t in str(v).split(",") if t.strip()]
            )
            raw_items.append((role, toks))
        return raw_items

    for spec in specs:
        s = str(spec).strip()
        if not s:
            continue
        for part in _ROLE_PAIR_SPLIT_RE.split(s):
            p = part.strip()
            if "=" not in p:
                raise ValueError(
                    f"--role-widths {spec!r}: expected ROLE=W1,W2,... (e.g. core=6,experts=4 or experts=fq3,fq4)"
                )
            role_s, widths_s = p.split("=", 1)
            raw_items.append((role_s.strip().lower(), [t.strip() for t in widths_s.split(",") if t.strip()]))
    return raw_items


def parse_role_widths_with_core(
    specs: list[str] | tuple[str, ...] | dict[str, tuple[str, ...] | list[str]] | None,
    *,
    width_alias: dict[str, str],
    width_order: tuple[str, ...],
    head_allowed: tuple[str, ...],
    fmt_label: str = "1.0",
) -> dict[str, tuple[str, ...]]:
    """Parse ``--role-widths`` supporting comma-separated pairs and ``core=`` shorthand.

    ``core`` expands to ``("attn", "linear_attn", "shared", "mlp")``; any explicit role
    (e.g. ``mlp=4``, ``attn=fq6``) overrides ``core`` regardless of ordering.
    """
    raw_items = split_role_width_specs(specs)
    if not raw_items:
        return {}

    core_widths: tuple[str, ...] | None = None
    explicit_out: dict[str, tuple[str, ...]] = {}
    valid_roles = (*rules.CONSTRAINABLE_ROLES, "core")
    for role, toks in raw_items:
        if role in rules.PLAIN8_PINNED_ROLES or role in rules.EXACT_PINNED_ROLES:
            raise ValueError(f"--role-widths: role {role!r} is pinned by contract and cannot be overridden")
        if role not in valid_roles:
            raise ValueError(
                f"--role-widths: unknown role {role!r}; expected one of {', '.join(valid_roles)}"
            )
        if not toks:
            raise ValueError(f"--role-widths: role {role!r} must specify at least one width")
        parsed_set: set[str] = set()
        for tok in toks:
            canon = width_alias.get(tok.lower())
            if canon is None:
                sfx = f" in {fmt_label}" if fmt_label != "1.0" else ""
                raise ValueError(
                    f"--role-widths: unknown width {tok!r} for role {role!r}{sfx}; "
                    f"expected values from {', '.join(width_order)}"
                )
            if role == "lm_head" and canon not in head_allowed:
                raise ValueError(
                    f"--role-widths: lm_head only supports widths in {head_allowed}, got {tok!r}"
                )
            parsed_set.add(canon)
        ordered = tuple(w for w in width_order if w in parsed_set)
        if role == "core":
            core_widths = ordered
        else:
            explicit_out[role] = ordered

    out: dict[str, tuple[str, ...]] = {}
    if core_widths is not None:
        for r in CORE_ROLES:
            out[r] = core_widths
    out.update(explicit_out)
    return out


def is_all_model_roles_pinned(
    info: dict[str, Any],
    role_widths: dict[str, tuple[str, ...] | list[str]] | None,
) -> bool:
    """True when every non-pinned trunk role present in ``info['units']`` (and optional ``lm_head``) is pinned to 1 width."""
    if not role_widths:
        return False
    trunk_roles = {
        str(u.role)
        for u in (info.get("units") or ())
        if str(u.role) not in rules.PLAIN8_PINNED_ROLES
    }
    if not trunk_roles:
        return False
    for r in trunk_roles:
        ws = role_widths.get(r)
        if not ws or len(ws) != 1:
            return False
    if "lm_head" in role_widths and len(role_widths["lm_head"]) != 1:
        return False
    return True


def implied_pinned_bpw(
    info: dict[str, Any],
    role_widths: dict[str, tuple[str, ...] | list[str]],
    *,
    width_bits: dict[str, float],
) -> float:
    """Compute the exact trunk average bits/weight implied when every model role is pinned to 1 width."""
    units = info.get("units") or ()
    mapped_params = int(info.get("mapped_params") or 0)
    if mapped_params <= 0:
        return 4.0
    weighted_bits = 0.0
    for u in units:
        if u.role in rules.PLAIN8_PINNED_ROLES:
            w = "8"
        else:
            w = str(role_widths[u.role][0])
        weighted_bits += float(u.numel) * float(width_bits[w])
    return round(weighted_bits / float(mapped_params), 6)


def should_use_smart_moe(
    *,
    fitq_fmt: str,
    is_moe: bool,
    preset: str,
    target_bpw: float | None,
    has_explicit_sens: bool,
    has_width_map: bool,
    has_bits: bool,
    all_roles_pinned: bool,
) -> bool:
    """Decide whether FITQ 2.0-dev MoE conversion uses Smart MoE (0-sens 1-pass route+energy)."""
    if (
        fitq_fmt != "2.0-dev"
        or not is_moe
        or has_explicit_sens
        or has_width_map
        or has_bits
        or all_roles_pinned
    ):
        return False
    if preset == "fast":
        return True
    if preset == "balanced":
        bpw_v = float(target_bpw) if target_bpw is not None else 4.0
        return bpw_v >= SMART_MOE_BALANCED_MIN_BPW - 1e-9
    return False


def build_smart_moe_route_stage(
    *,
    model_dir: Path,
    effective_text_dir: Path,
    route_dir: Path,
    stage_device: str,
    gpus: list[str],
    model_settings: str | None,
    offload_argv: list[str],
    max_rows: int = 128,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """Build the ``route_stats`` stage (single-GPU or multi-GPU shard+merge) for Smart MoE."""
    def _cmd(out_p: Path, dev_s: str, extra: list[str] | None = None) -> list[str]:
        av = [
            "--model", str(model_dir), "--text", str(effective_text_dir),
            "--out", str(out_p), "--device", dev_s,
            "--max-rows", str(int(max_rows)), "--max-tokens", str(int(max_tokens)),
        ]
        if model_settings:
            av += ["--model-settings", str(model_settings)]
        if extra:
            av += list(extra)
        return av + list(offload_argv)

    stage: dict[str, Any] = {
        "name": "route_stats",
        "module": "fitq.budget.smart_moe",
        "argv": _cmd(route_dir, stage_device),
    }
    if len(gpus) > 1:
        n_g = len(gpus)
        shards, shard_dirs = [], []
        for idx_g, gid in enumerate(gpus):
            sdir = route_dir / f"shard_{idx_g}"
            shard_dirs.append(str(sdir))
            shards.append({
                "gpu": gid,
                "out": str(sdir),
                "shard": f"{idx_g}/{n_g}",
                "argv": _cmd(sdir, "cuda:0", ["--shard", f"{idx_g}/{n_g}"]),
            })
        stage["multi_gpu"] = {
            "mode": "shard_merge",
            "gpus": list(gpus),
            "shards": shards,
            "merge_argv": ["--merge", *shard_dirs, "--out", str(route_dir)],
        }
    return stage


def build_smart_moe_stages(
    *,
    model_dir: Path,
    effective_text_dir: Path,
    work_dir: Path,
    effective_width_map: str | None,
    stage_device: str,
    gpus: list[str],
    opts: dict[str, Any],
    offload_argv: list[str],
    eff_base_rows: int,
    eff_seq_len: int,
    per_expert_opt: bool | None,
    eff_allow_lowbit: bool,
    fitq_fmt: str,
) -> tuple[list[dict[str, Any]], str]:
    """Build Smart MoE ``(route_stats, plan_map)`` stages and return ``(stages, effective_width_map)``."""
    from fitq.budget.solver import build_automap_kwargs

    route_dir = work_dir / "route_stats"
    route_stage = build_smart_moe_route_stage(
        model_dir=model_dir, effective_text_dir=effective_text_dir, route_dir=route_dir,
        stage_device=stage_device, gpus=gpus, model_settings=opts["model_settings"],
        offload_argv=offload_argv, max_rows=eff_base_rows, max_tokens=eff_seq_len,
    )
    plan_map_out = Path(effective_width_map) if effective_width_map else (work_dir / "auto_width_map.json")
    pm_bpw = opts["bpw"] if (opts["bpw"] is not None or opts["target_gb"] is not None or opts["vram_gib"] is not None) else 4.0
    plan_map_cfg = {
        **build_automap_kwargs(opts, bpw=pm_bpw, sensitivity_dir=str(route_dir), allow_lowbit=eff_allow_lowbit),
        "model": str(model_dir), "out_map": str(plan_map_out),
        "out_result": str(work_dir / "plan_map_result.json"),
        "per_expert": (True if per_expert_opt is None else per_expert_opt),
        "fitq_format": fitq_fmt, "smart_moe": True,
    }
    plan_map_cfg.pop("alloc", None)
    pm_stage = {
        "name": "plan_map", "module": "fitq.budget.automap",
        "argv": ["--json-config", json.dumps(plan_map_cfg, sort_keys=True)], "config": plan_map_cfg,
    }
    return [route_stage, pm_stage], str(plan_map_out)


def partition_verify_targets(
    flagged: list[dict[str, Any]],
    n_gpus: int,
    n_layers: int,
) -> list[list[dict[str, Any]]]:
    """Partition flagged dense units across ``min(n_gpus, len(flagged))`` GPUs balanced by ``(n_layers - layer)``."""
    k = min(max(1, int(n_gpus)), len(flagged))
    if k <= 1:
        return [list(flagged)] if flagged else []
    ordered = sorted(
        flagged,
        key=lambda fl: (-(max(1, int(n_layers) - int(fl["layer"]))), int(fl["layer"]), str(fl["uid"])),
    )
    bins: list[list[dict[str, Any]]] = [[] for _ in range(k)]
    loads = [0] * k
    for fl in ordered:
        w = max(1, int(n_layers) - int(fl["layer"]))
        bi = min(range(k), key=lambda i: (loads[i], len(bins[i]), i))
        bins[bi].append(fl)
        loads[bi] += w
    return [b for b in bins if b]


def merge_verify_lowbit_shards(
    sens_path: Path,
    shard_paths: list[Path],
    *,
    fmt: str = "1.0",
) -> dict[str, Any]:
    """Atomically merge parallel ``verify_lowbit`` shard measurements into ``sensitivity.json``."""
    from fitq.budget.probe_math import (
        _combine_domain_curves,
        low_probe_width_for_unit,
        patch_curve_with_measured_lowbit,
    )

    doc = json.loads(sens_path.read_text(encoding="utf-8"))
    probe_points = doc.get("probe_points") if isinstance(doc.get("probe_points"), dict) else None
    probe_pair = doc.get("probe_pair") if isinstance(doc.get("probe_pair"), str) else None
    dom_units = doc.get("domain_units") if isinstance(doc.get("domain_units"), dict) else None
    all_uids = list(doc["units"].keys())
    lv_sec = doc.setdefault("lowbit_verified_units", {})
    merged_verified: dict[str, dict[str, Any]] = {}

    for sp in shard_paths:
        sdoc = json.loads(sp.read_text(encoding="utf-8"))
        for item in sdoc.get("results") or ():
            uid = str(item["uid"])
            w_t = str(item["width"])
            role = str(item["role"])
            d_kls = {str(d): float(v) for d, v in (item.get("per_domain") or {}).items()}
            domains = sorted(d_kls.keys())
            lp_w, _ = low_probe_width_for_unit(role, probe_points, probe_pair=probe_pair, fmt=fmt)
            old_curve = doc["units"].get(uid) or {}
            old_pred = float(old_curve.get(w_t, 0.0))
            if dom_units is not None and len(domains) > 1:
                for d in domains:
                    if isinstance(dom_units.get(d), dict) and uid in dom_units[d]:
                        dom_units[d][uid] = patch_curve_with_measured_lowbit(
                            dom_units[d][uid], w_t, d_kls[d], lp_w, fmt=fmt,
                        )
                recomb = _combine_domain_curves(dom_units, all_uids)
                if uid in recomb:
                    doc["units"][uid] = recomb[uid]
            else:
                meas_mean = sum(d_kls.values()) / float(max(1, len(d_kls)))
                doc["units"][uid] = patch_curve_with_measured_lowbit(
                    old_curve, w_t, meas_mean, lp_w, fmt=fmt,
                )
            new_kl = float(doc["units"][uid][w_t])
            rec = {
                "width": w_t,
                "low_probe_width": lp_w,
                "predicted_kl": round(old_pred, 10),
                "measured_kl": round(new_kl, 10),
                "ratio": round(new_kl / max(old_pred, 1e-12), 4),
                "per_domain": {d: round(v, 10) for d, v in sorted(d_kls.items())},
            }
            lv_sec.setdefault(uid, {})[w_t] = rec
            merged_verified.setdefault(uid, {})[w_t] = rec

    atomic_write_json(sens_path, doc, indent=2, sort_keys=True, trailing_newline=True)
    return {"path": str(sens_path), "verified": merged_verified, "document": doc}


def run_verify_lowbit_for_plan_map(
    *,
    model_p: Path,
    cfg: dict[str, Any],
    gen: dict[str, Any],
    am_kw: dict[str, Any],
    pm_fmt: str,
    verify_lowbit_ctx: dict[str, Any],
    single_gpu_env: dict[str, str] | None,
    run_stage_fn,
    spawn_stage_fn,
    terminate_procs_fn,
    gpu_env_fn,
) -> dict[str, Any]:
    """Run up to 2 rounds of ``verify_lowbit`` (sharded across all selected GPUs when ``>1`` GPU & ``>1`` unit)."""
    from fitq.budget import automap
    from fitq.convert.runtime.subprocess_orch import run_parallel_clean

    info_v = (
        automap.inspect_model(model_p, model_settings=cfg.get("model_settings"), fmt=pm_fmt)
        if pm_fmt == "2.0-dev"
        else automap.inspect_model(model_p, model_settings=cfg.get("model_settings"))
    )
    n_layers = int(info_v.get("n_layers") or 1)
    sens_dir = Path(cfg["sensitivity_dir"])
    sens_path = sens_dir if sens_dir.is_file() else (sens_dir / "sensitivity.json")
    gpu_ids = [str(g) for g in (verify_lowbit_ctx.get("gpus") or ())]
    base_env = dict(verify_lowbit_ctx.get("ram_env") or {})

    def _base_argv(dev_s: str) -> list[str]:
        av = [
            "--model", str(model_p),
            "--text", str(verify_lowbit_ctx["text_dir"]),
            "--out", str(sens_dir),
            "--device", dev_s,
        ]
        if pm_fmt != "1.0":
            av += ["--format", pm_fmt]
        if cfg.get("model_settings"):
            av += ["--model-settings", str(cfg["model_settings"])]
        if verify_lowbit_ctx.get("single_node"):
            av.append("--single-node")
        if verify_lowbit_ctx.get("seed") is not None:
            av += ["--seed", str(verify_lowbit_ctx["seed"])]
        av += list(verify_lowbit_ctx.get("offload_argv") or ())
        return av

    for round_i in range(2):
        flagged = automap.find_dense_units_below_probe(gen["width_map"], info_v["units"], sens_dir, fmt=pm_fmt)
        if not flagged:
            break
        desc = ", ".join(f"{fl['uid']}@{fl['width']}(<{fl['low_probe_width']})" for fl in flagged[:6])
        if len(gpu_ids) > 1 and len(flagged) > 1:
            shards = partition_verify_targets(flagged, len(gpu_ids), n_layers)
            print(
                f"[fitq quantize] verifying {len(flagged)} dense unit(s) below low probe across "
                f"{len(shards)} GPUs ({','.join(gpu_ids[:len(shards)])}): {desc}",
                flush=True,
            )
            clean_dir = sens_dir / f".verify_lowbit_clean_r{round_i}_{os.getpid()}"
            shard_dir = sens_dir / f".verify_lowbit_shards_r{round_i}_{os.getpid()}"
            shard_dir.mkdir(parents=True, exist_ok=True)
            procs = []
            try:
                sdoc_cur = json.loads(sens_path.read_text(encoding="utf-8"))
                doc_rows = int(sdoc_cur.get("rows") or 32)
                doc_seq = int(sdoc_cur.get("seq_len") or 1024)
                doc_seed = int(sdoc_cur.get("seed") or 0)
                clean_argv = _base_argv("cuda:0") + [
                    "--max-rows", str(doc_rows), "--max-tokens", str(doc_seq),
                    "--route-rows", str(doc_rows), "--clean-cache", str(clean_dir), "--clean-only",
                ]
                if "--seed" not in clean_argv:
                    clean_argv += ["--seed", str(doc_seed)]
                if len(gpu_ids) > 1:
                    c_rc = run_parallel_clean(
                        "fitq.budget.auto_sensitivity", clean_argv,
                        clean_cache_dir=clean_dir, gpus=gpu_ids[:len(shards)],
                        extra_env=base_env or None,
                        run_stage_fn=run_stage_fn, spawn_stage_fn=spawn_stage_fn,
                        terminate_procs_fn=terminate_procs_fn,
                    )
                else:
                    c_rc = run_stage_fn(
                        "fitq.budget.auto_sensitivity", clean_argv,
                        extra_env={**base_env, **gpu_env_fn(gpu_ids[0])},
                    )
                if c_rc != 0:
                    raise automap.AutoMapError(f"low-bit verify clean cache build failed with exit code {c_rc}")

                shard_paths: list[Path] = []
                for idx_s, sh_targets in enumerate(shards):
                    sp = shard_dir / f"vshard_{idx_s}.json"
                    shard_paths.append(sp)
                    v_av = _base_argv("cuda:0") + ["--clean-cache", str(clean_dir), "--verify-out", str(sp)]
                    for fl in sh_targets:
                        v_av += ["--verify-lowbit", f"{fl['uid']}={fl['width']}"]
                    env_i = {**base_env, **gpu_env_fn(gpu_ids[idx_s])}
                    procs.append(spawn_stage_fn("fitq.budget.auto_sensitivity", v_av, extra_env=env_i))

                bad_rc = 0
                for pr in procs:
                    rc = int(pr.wait())
                    if rc != 0:
                        bad_rc = bad_rc or rc
                        terminate_procs_fn([p for p in procs if p is not pr])
                if bad_rc != 0:
                    raise automap.AutoMapError(f"parallel low-bit dense verification failed with exit code {bad_rc}")
                merge_verify_lowbit_shards(sens_path, shard_paths, fmt=pm_fmt)
            finally:
                terminate_procs_fn(procs)
                shutil.rmtree(clean_dir, ignore_errors=True)
                shutil.rmtree(shard_dir, ignore_errors=True)
        else:
            v_argv = _base_argv(str(verify_lowbit_ctx["device"]))
            for fl in flagged:
                v_argv += ["--verify-lowbit", f"{fl['uid']}={fl['width']}"]
            print(
                f"[fitq quantize] verifying {len(flagged)} dense unit(s) assigned below low probe width: {desc}",
                flush=True,
            )
            v_rc = run_stage_fn(
                "fitq.budget.auto_sensitivity", v_argv,
                extra_env=(dict(single_gpu_env) if single_gpu_env else None),
            )
            if v_rc != 0:
                raise automap.AutoMapError(f"low-bit dense verification failed with exit code {v_rc}")
        gen = automap.generate(model_p, **am_kw)
    return gen


def price_lm_head_from_trunk(
    *,
    lm_head_unit,
    head_allowed: tuple[str, ...],
    solve_units,
    allowed: dict[str, tuple[str, ...]],
    pos: dict[str, int],
    raw_q,
    base_q,
    global_pe_res: dict | None,
    speed_weight: float = 0.0,
) -> tuple[str, float]:
    """Price ``lm_head`` consistently under ``--bpw`` using the trunk's marginal KL-per-byte cutoff.

    In ``--size``/``--vram`` mode, ``lm_head`` competes directly inside the solver at the same
    marginal KL-per-byte shadow price ``lam_trunk``. Under ``--bpw`` mode, ``lm_head`` is excluded
    from the trunk byte cap so trunk ``bpw`` stays exact; pricing ``lm_head`` against ``lam_trunk``
    keeps ``lm_head`` width selection consistent between ``--bpw`` and matching ``--size``/``--vram``.
    """
    import statistics

    if not head_allowed:
        return "8", 0.0
    if len(head_allowed) == 1:
        return head_allowed[0], 0.0

    lam_trunk: float
    if global_pe_res is not None and "lagrange_lambda" in global_pe_res:
        lam_star = max(0.0, float(global_pe_res.get("lagrange_lambda", 0.0)))
        s_q = max(1e-18, float(global_pe_res.get("s_q", 1.0)))
        lam_trunk = lam_star * s_q / max(1e-12, 1.0 - float(speed_weight))
    else:
        taken_slopes: list[float] = []
        skipped_slopes: list[float] = []
        for u in solve_units:
            al = allowed.get(u.uid) or ()
            if len(al) < 2 or u.uid not in pos:
                continue
            j = int(pos[u.uid])
            if j > 0:
                dq = float(raw_q(u, al[j - 1]) - raw_q(u, al[j]))
                db = float(u.storage_bytes(al[j]) - u.storage_bytes(al[j - 1]))
                if db > 1e-9 and dq > 0.0:
                    taken_slopes.append(dq / db)
            if j + 1 < len(al):
                dq = float(raw_q(u, al[j]) - raw_q(u, al[j + 1]))
                db = float(u.storage_bytes(al[j + 1]) - u.storage_bytes(al[j]))
                if db > 1e-9 and dq > 0.0:
                    skipped_slopes.append(dq / db)
        if not skipped_slopes:
            lam_trunk = 0.0
        elif not taken_slopes:
            lam_trunk = max(skipped_slopes)
        else:
            ts = sorted(taken_slopes)
            ss = sorted(skipped_slopes)
            k_t = max(1, min(len(ts), len(ts) // 6))
            k_s = max(1, min(len(ss), len(ss) // 6))
            hi = float(statistics.median(ts[:k_t]))
            lo = float(statistics.median(ss[-k_s:]))
            lam_trunk = max(0.0, 0.5 * (lo + hi))

    best_w = min(
        head_allowed,
        key=lambda w: (
            float(base_q(lm_head_unit, w)) + lam_trunk * float(lm_head_unit.storage_bytes(w)),
            float(lm_head_unit.storage_bytes(w)),
        ),
    )
    return best_w, float(lam_trunk)
