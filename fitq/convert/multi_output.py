# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Single-pass concurrent multi-output conversion (``--also-out OUT=SPEC``).

Encodes primary ``--out`` plus ``K`` additional complete FITQ 2.0 output folders in ONE
forward pass, ONE weight load/dequant, ONE ``H_in``/``H_out`` capture, and ONE Cholesky
factorization per matrix/expert:
  - Identical-code deduplication: tensors resolving to the exact same effective
    quantization settings (same tensor, role, rounding mode, code, effort, starts, and
    scale/refit configuration) are quantized ONCE and reused across all matching outputs.
  - Distinct-code multi-encoding while hot: tensors whose outputs request different codes
    (e.g. ``fq4`` in primary vs ``fq2``/``fq1p5``/``fq3`` in secondary) run independent
    quantizer + LDLQ + row-scale refit calls while rotated ``W``, ``H_in`` Cholesky, and
    ``H_out`` Cholesky remain hot, with zero ``s_row`` leakage across widths or roles.
  - Activation carry contract: follows the run's carry mode (clean teacher-forced
    activations on MoE / upstream-off runs, or primary-driven compressed activations when
    upstream error correction is active), recorded path-free in ``meta.multi_output``.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from fitq.convert import widthmap as wm
from fitq.convert.capture import drop_spill
from fitq.convert.cli_args import effective_moe_keep, recipe_of, role_choices
from fitq.convert.layer import LayerCtx, shared_down_hout_from_dense
from fitq.convert.multi_round import (
    SharedCholeskyCache,
    choice_dedup_key,
    round_dense_multi,
    round_experts_multi,
)
from fitq.convert.protect import plan as protect_plan
from fitq.convert.roles import PACKED_ROLES
from fitq.convert.runtime.atomic import atomic_torch_save, atomic_write_json
from fitq.convert.runtime.version import deploy_record, version as converter_version
from fitq.convert.runtime.workers import LayerStatus
from fitq.format.codes import CodeChoice
from fitq.format.container import (
    FILE_EXT,
    HxFormatError,
    MANIFEST_NAME,
    SAFETENSORS_EXT,
    read as fitq_read,
    save_prepacked_source,
)
from fitq.format.records import SignVector
from fitq.format.writer import check_no_checkpoint_overwrite


@dataclass
class AlsoOutSpec:
    """Parsed CLI ``--also-out OUT=SPEC`` entry."""

    index: int
    raw: str
    folder: Path
    kind: str  # "width_map" | "uniform"
    spec_path: Path | None = None
    uniform_spec: str | None = None


@dataclass
class SecondaryOutput:
    """Resolved per-output configuration, context, recipe, and workdir."""

    index: int
    spec: AlsoOutSpec
    folder: Path
    out: Path
    work_dir: Path
    args: argparse.Namespace
    choice: CodeChoice
    role_choice: dict
    width_choice: dict
    prot: Any
    rec: dict
    ctx: LayerCtx
    sig_inputs: dict
    sig: str
    sig_summary: dict


@dataclass
class MultiOutputPlan:
    """Resolved multi-output plan shared across driver stages."""

    outputs: list[SecondaryOutput]
    sig_entries: list[dict]
    up_on: bool
    stats: dict[str, int] = field(
        default_factory=lambda: {
            "dense_unique": 0,
            "dense_reused": 0,
            "experts_unique": 0,
            "experts_reused": 0,
        }
    )

    @property
    def num_outputs(self) -> int:
        return 1 + len(self.outputs)

    @property
    def activation_carry(self) -> str:
        return "primary_upstream" if self.up_on else "clean"

    def all_ctxs(self, primary_ctx: LayerCtx) -> list[LayerCtx]:
        return [primary_ctx, *(sec.ctx for sec in self.outputs)]


def _is_uniform_spec(spec_s: str) -> bool:
    s = spec_s.strip()
    if s == "plain8":
        return True
    return bool(s != "exact" and wm.WIDTH_RX.fullmatch(s))


def validate_multi_output_flags(a: argparse.Namespace) -> None:
    """Refuse CLI combinations incompatible with ``--also-out`` before any compute."""
    if not getattr(a, "also_out", None):
        return
    if getattr(a, "record_to", None):
        raise SystemExit("--also-out cannot be combined with --record-to (recording writes no quantized outputs)")
    if getattr(a, "dense_only", False):
        raise SystemExit("--also-out cannot be combined with --dense-only")
    if int(getattr(a, "pipeline", 0) or 0) > 0:
        raise SystemExit("--also-out requires --pipeline 0")
    if getattr(a, "low_disk", False):
        raise SystemExit(
            "--also-out cannot be combined with --low-disk-noresume "
            "(layer checkpoints are retained until all outputs finish assembling)"
        )


def parse_also_out_specs(
    raw_specs: list[str],
    *,
    primary_out: Path,
    work: Path,
    model_dir: Path,
) -> list[AlsoOutSpec]:
    """Parse and validate repeatable ``--also-out OUT=SPEC`` flags up front."""
    if not raw_specs:
        return []
    prim_res = primary_out.resolve()
    work_res = work.resolve()
    model_res = model_dir.resolve()
    seen_dirs: dict[Path, str] = {prim_res: "--out"}
    parsed: list[AlsoOutSpec] = []
    for idx, raw in enumerate(raw_specs):
        out_raw, sep, spec_raw = str(raw).partition("=")
        out_s, spec_s = out_raw.strip(), spec_raw.strip()
        if not sep or not out_s or not spec_s:
            raise SystemExit(
                f"--also-out {raw!r}: expected OUT=WIDTH_MAP_PATH or OUT=BITS|CODE[:EFFORT] "
                f"(e.g. --also-out out_2bpw=map_2bpw.json)"
            )
        folder = Path(out_s)
        if folder.suffix in (FILE_EXT, SAFETENSORS_EXT) or (folder.exists() and not folder.is_dir()):
            raise SystemExit(
                f"--also-out {raw!r}: output must be a model folder (receives {MANIFEST_NAME}), got {folder}"
            )
        f_res = folder.resolve()
        if f_res in seen_dirs:
            raise SystemExit(
                f"--also-out {raw!r}: output folder {folder} collides with {seen_dirs[f_res]}"
            )
        if f_res == model_res:
            raise SystemExit(f"--also-out {raw!r}: output folder {folder} cannot equal --model {model_dir}")
        if f_res == work_res or f_res.is_relative_to(work_res) or work_res.is_relative_to(f_res):
            raise SystemExit(f"--also-out {raw!r}: output folder {folder} overlaps --work {work}")
        seen_dirs[f_res] = f"--also-out[{idx}] ({folder})"

        cand_path = Path(spec_s)
        if cand_path.is_file():
            parsed.append(AlsoOutSpec(index=idx, raw=raw, folder=folder, kind="width_map", spec_path=cand_path))
        elif _is_uniform_spec(spec_s):
            u_spec = "8" if spec_s == "plain8" else spec_s
            parsed.append(AlsoOutSpec(index=idx, raw=raw, folder=folder, kind="uniform", uniform_spec=u_spec))
        else:
            parsed.append(AlsoOutSpec(index=idx, raw=raw, folder=folder, kind="width_map", spec_path=cand_path))
    return parsed


def already_done_outputs(work: Path) -> set[int]:
    """Return output indices already completed in ``work/state.json`` (empty on fresh runs)."""
    sp = work / "state.json"
    if not sp.is_file():
        return set()
    try:
        doc = json.loads(sp.read_text(encoding="utf-8"))
        return {int(x) for x in (doc.get("outputs_done") or [])}
    except (OSError, ValueError, TypeError):
        return set()


def init_multi_output_startup(a: argparse.Namespace, folder: Path, out: Path, work: Path) -> list[AlsoOutSpec]:
    """Upfront validation & overwrite checks for primary and any ``--also-out`` outputs."""
    from fitq.convert.runtime import low_disk

    validate_multi_output_flags(a)
    also_specs = parse_also_out_specs(
        list(getattr(a, "also_out", None) or ()),
        primary_out=folder,
        work=work,
        model_dir=Path(a.model),
    )
    if not a.worker and not getattr(a, "fingerprint", False):
        done_set = already_done_outputs(work) if also_specs else set()
        try:
            if 0 not in done_set and not (getattr(a, "low_disk", False) and low_disk.publishing(work, folder)):
                check_no_checkpoint_overwrite(out)
        except HxFormatError as e:
            raise SystemExit(str(e)) from None
        if also_specs:
            check_secondary_overwrites(also_specs, done_indices=done_set)
    return also_specs


def dispatch_assemble(multi_plan: MultiOutputPlan | None, *, assemble_fn, cleanup_fn, save_state_fn, **kw) -> None:
    """Dispatch final assembly to single-output ``assemble_and_write`` or ``assemble_all_outputs``."""
    if multi_plan is None:
        assemble_fn(**kw)
        return
    assemble_all_outputs(
        plan=multi_plan,
        assemble_fn=assemble_fn,
        cleanup_fn=cleanup_fn,
        save_state_fn=save_state_fn,
        **kw,
    )


def check_secondary_overwrites(specs: list[AlsoOutSpec], *, done_indices: set[int] | None = None) -> None:
    """Refuse overwriting an existing checkpoint in any secondary output folder not already finished."""
    done = done_indices or set()
    for sp in specs:
        if (sp.index + 1) in done:
            continue
        try:
            check_no_checkpoint_overwrite(sp.folder / MANIFEST_NAME)
        except HxFormatError as e:
            raise SystemExit(f"--also-out[{sp.index}]: {e}") from None


def resolve_multi_output_plan(
    specs: list[AlsoOutSpec],
    *,
    a: argparse.Namespace,
    arch,
    st,
    work: Path,
    primary_choice: CodeChoice,
    primary_role_choice: dict,
    primary_sig_inputs: dict,
    mtp_choice,
    head_choice,
    up_on: bool,
    log,
    mtp_experts_choice=None,
) -> MultiOutputPlan | None:
    """Validate every secondary width-map/spec against ``arch.ck`` before compute and build ``MultiOutputPlan``."""
    if not specs:
        return None
    unit_roles = wm.units(arch.ck)
    mk = effective_moe_keep(a)
    outputs: list[SecondaryOutput] = []
    sig_entries: list[dict] = []

    for sp in specs:
        sec_a = argparse.Namespace(**vars(a))
        sec_a.out = str(sp.folder)
        sec_a.also_out = []
        sec_a._width_map = None
        if sp.kind == "width_map":
            assert sp.spec_path is not None
            groups, wm_sha = wm.load(sp.spec_path)
            sec_choice = primary_choice
            sec_role_choice = dict(primary_role_choice)
            sec_width_choice = wm.resolve(
                groups,
                unit_roles,
                sec_choice,
                sec_role_choice,
                bool(a.allow_split_groups),
                None,
                a.kernel,
                st=st,
                moe_keep=mk,
                default_effort_override=a.effort,
            )
            sec_a.width_map = str(sp.spec_path)
            sec_a._width_map = (groups, wm_sha)
            sec_prot = protect_plan(
                sec_a, arch, sec_choice, sec_role_choice, mtp_choice, head_choice,
                a.table_choice, a.embedding_choice, log=None, mtp_experts_choice=mtp_experts_choice,
            )
            sec_rec = recipe_of(sec_a, sec_choice, st)
            sec_rec["width_map"]["choices"] = wm.record(sec_width_choice, unit_roles, st)
            if sec_prot is not None:
                if sec_prot.mode != "off":
                    sec_rec["protect"] = sec_prot.record()
                if sec_width_choice and sec_prot.map_wins(sec_width_choice, unit_roles, arch.ck):
                    if sec_prot.mode != "off":
                        sec_rec["protect"] = sec_prot.record()
            counts_s = ", ".join(f"{k} {n}" for k, n in wm.counts(sec_width_choice).items()) or "none"
            log(f"also-out[{sp.index}] -> {sp.folder}: width map ({len(groups)} keys -> {len(sec_width_choice)} tensors: {counts_s})")
        else:
            assert sp.uniform_spec is not None
            sec_a.width_map = None
            sec_a.allow_split_groups = False
            if sp.uniform_spec == "8":
                sec_choice = primary_choice
                sec_role_choice = dict(primary_role_choice)
                sec_width_choice = {u: "plain8" for u, r in unit_roles.items() if r in PACKED_ROLES}
                sec_prot = protect_plan(
                    sec_a, arch, sec_choice, sec_role_choice, mtp_choice, head_choice,
                    a.table_choice, a.embedding_choice, log=None, mtp_experts_choice=mtp_experts_choice,
                )
                sec_rec = recipe_of(sec_a, sec_choice, st)
                sec_rec["uniform_trunk"] = "plain8"
                sec_rec.setdefault("deviations", {})["uniform_trunk"] = "plain8"
                if sec_prot is not None and sec_prot.mode != "off":
                    sec_rec["protect"] = sec_prot.record()
            else:
                sec_choice = wm.width_choice(
                    sp.uniform_spec,
                    primary_choice,
                    None,
                    a.kernel,
                    default_effort_override=a.effort,
                )
                if not isinstance(sec_choice, CodeChoice):
                    raise SystemExit(f"--also-out[{sp.index}]: unsupported uniform spec {sp.uniform_spec!r}")
                sec_a.bits = sec_choice.bits_per_weight
                sec_a.code = sec_choice.name
                sec_a.effort = sec_choice.effort
                sec_role_choice = role_choices(sec_a, sec_choice, st)
                # Keep PLAIN8_PINNED_ROLES (mixer/ple_proj/indexer) pinned to plain8 on uniform
                # --also-out specs unless explicitly overridden via --role-code, matching automap
                # and fisher_hout (which skips H_out capture for these roles).
                from fitq.budget.rules import PLAIN8_PINNED_ROLES
                for _pinned_role in PLAIN8_PINNED_ROLES:
                    sec_role_choice.setdefault(_pinned_role, "plain8")
                sec_width_choice = {}
                sec_prot = protect_plan(
                    sec_a, arch, sec_choice, sec_role_choice, mtp_choice, head_choice,
                    a.table_choice, a.embedding_choice, log=None, mtp_experts_choice=mtp_experts_choice,
                )
                sec_rec = recipe_of(sec_a, sec_choice, st)
                if sec_prot is not None and sec_prot.mode != "off":
                    sec_rec["protect"] = sec_prot.record()
            log(f"also-out[{sp.index}] -> {sp.folder}: uniform {sp.uniform_spec} ({sec_choice.name}:{sec_choice.effort})")

        sec_sig_inputs = dict(primary_sig_inputs)
        sec_sig_inputs.pop("also_outputs", None)
        sec_sig_inputs["recipe"] = sec_rec
        sec_sig_inputs["code"] = sec_choice.describe()
        if sec_role_choice:
            sec_sig_inputs["role_codes"] = {
                r: (c if isinstance(c, str) else c.describe())
                for r, c in sorted(sec_role_choice.items())
            }
        else:
            sec_sig_inputs.pop("role_codes", None)
        sec_sig = hashlib.sha256(json.dumps(sec_sig_inputs, sort_keys=True, default=str).encode()).hexdigest()
        sig_summary = {
            "index": sp.index,
            "kind": sp.kind,
            "sig": sec_sig,
            "code": sec_choice.describe(),
            "recipe": sec_rec,
        }
        sig_entries.append(sig_summary)

        sec_work = work / "also" / str(sp.index)
        (sec_work / "layers").mkdir(parents=True, exist_ok=True)
        (sec_work / "fp").mkdir(parents=True, exist_ok=True)
        outputs.append(
            SecondaryOutput(
                index=sp.index,
                spec=sp,
                folder=sp.folder,
                out=sp.folder / MANIFEST_NAME,
                work_dir=sec_work,
                args=sec_a,
                choice=sec_choice,
                role_choice=sec_role_choice,
                width_choice=sec_width_choice,
                prot=sec_prot,
                rec=sec_rec,
                ctx=None,  # type: ignore[arg-type]  # populated in bind_primary_ctx
                sig_inputs=json.loads(json.dumps(sec_sig_inputs, default=str)),
                sig=sec_sig,
                sig_summary=sig_summary,
            )
        )
    plan = MultiOutputPlan(outputs=outputs, sig_entries=sig_entries, up_on=bool(up_on))
    primary_sig_inputs["also_outputs"] = plan.sig_entries
    return plan


def bind_primary_ctx(plan: MultiOutputPlan | None, primary_ctx: LayerCtx) -> None:
    """Attach each secondary output's isolated ``LayerCtx`` cloned from ``primary_ctx``."""
    if plan is None:
        return
    for sec in plan.outputs:
        sec.ctx = dataclasses.replace(
            primary_ctx,
            choice=sec.choice,
            role_choice=sec.role_choice,
            width_choice=sec.width_choice,
            protect=sec.prot,
            signs_done=set(),
        )



# ----------------------------------------------------------------------------------------------------------------------
# Multi-output layer commit, resume recovery, and complete multi-folder assembly
# ----------------------------------------------------------------------------------------------------------------------
def all_layer_files_exist(work: Path, plan: MultiOutputPlan, l: int) -> bool:
    """True iff primary AND every secondary output have committed ``L{l:03d}.pt`` on disk."""
    name = f"L{l:03d}.pt"
    if not (work / "layers" / name).exists():
        return False
    return all((sec.work_dir / "layers" / name).exists() for sec in plan.outputs)


def ensure_state_also(state: dict, plan: MultiOutputPlan) -> None:
    """Ensure ``state['also']`` and ``state['outputs_done']`` are initialized for all secondary outputs."""
    also = state.setdefault("also", [])
    while len(also) < len(plan.outputs):
        also.append({"stats": {}, "layers": {}})
    state.setdefault("outputs_done", [])


def finish_layer_multi(
    l: int,
    *,
    block: bool,
    capd: Path,
    arch,
    clock,
    quantise_layer_fn,
    load_dense_task_fn,
    load_calls_fn,
    pending: list[int],
    layers_done_fn,
) -> None:
    """Finish one recorded layer in ``--round-from`` mode for multi-output conversion."""
    import gc

    if not block:
        return
    hres = load_dense_task_fn(capd / f"L{l:03d}.dense.pt")
    if hres is None:
        raise SystemExit(f"layer {l}: missing recorded dense stats ({capd}/L{l:03d}.dense.pt)")
    with arch.offload_phase_scope("full"):
        layer = arch.build_layer(l)
    ex_l = arch.experts(layer)
    calls_l = load_calls_fn(capd / f"L{l:03d}.calls.pt") if ex_l is not None else None
    with clock.phase("rounding"):
        nw = quantise_layer_fn(l, layer, hres, calls_l)
    del layer
    gc.collect()
    pending.remove(l)
    clock.progress(layers_done_fn(), nw)


def restore_secondary_layer_stats(state: dict, plan: MultiOutputPlan | None, todo: list[int], layer_prefix: str) -> None:
    """Restore any secondary output stats from committed ``L###.pt`` files missing after an earlier crash."""
    if plan is None:
        return
    from fitq.convert.runtime.workers import restore_layer_stats

    ensure_state_also(state, plan)
    for sec in plan.outputs:
        restore_layer_stats(state["also"][sec.index], sec.work_dir / "layers", todo, layer_prefix, mtp_prefix=None)


def quantise_layer_multi(
    *,
    l: int,
    layer,
    hres: dict,
    calls,
    ex,
    plan: MultiOutputPlan,
    primary_ctx: LayerCtx,
    arch,
    st,
    a,
    work: Path,
    capd: Path,
    state: dict,
    sig: str,
    hsrc,
    hout_internal: bool,
    file_names_hdr,
    up_on: bool,
    commit_primary_fn,
    log,
    prior_etap=None,
    prior_etap_apps: list[int] | None = None,
    store=None,
    hall_path: Path | None = None,
    n_workers_hint: int = 1,
    dense_sharded_fn=None,
    cds=None,
) -> int:
    """Quantize decoder layer ``l`` once for primary + all secondaries and commit atomically. ``cds``: the
    conversion's ``clean_dead_shares.Converter`` (--clean-dead empirical: measured once, for every output)."""
    ensure_state_also(state, plan)
    name = f"L{l:03d}"
    if all_layer_files_exist(work, plan, l):
        if not a.round_from:
            drop_spill(capd, name)
            from fitq.convert.dense_io import cleanup_dense_shards
            cleanup_dense_shards(capd / f"{name}.dshards")
        if hsrc is not None:
            hsrc.note(l, prior_files_read=(state.get("hout") or {}).get("files_read"), allow_pruned=bool(hout_internal))
        state.setdefault("layers", {})[str(l)] = LayerStatus.ASSEMBLED.value
        for sec in plan.outputs:
            sec_st = state["also"][sec.index]
            sec_st.setdefault("layers", {})[str(l)] = LayerStatus.ASSEMBLED.value
            if not any(k.startswith(arch.layer_prefix(l)) for k in sec_st["stats"]):
                saved = torch.load(sec.work_dir / "layers" / f"{name}.pt", weights_only=False)
                sec_st["stats"].update(saved.get("stats") or {})
        return 0

    ex = arch.experts(layer) if layer is not None else ex
    hl = hsrc.layer(l) if hsrc is not None else {"dense": None, "experts": None}
    pfx = arch.layer_prefix(l)
    ctxs = plan.all_ctxs(primary_ctx)

    try:
        if ex is None and store is not None and dense_sharded_fn is not None:
            dense_outs = dense_sharded_fn(layer, l, hres, hl["dense"], ctxs, store, stats_acc=plan.stats)
        else:
            dense_outs = round_dense_multi(layer, l, pfx, f"L{l}", hres, hl["dense"], ctxs, log, stats_acc=plan.stats)
        shared_dn_hout = (
            shared_down_hout_from_dense(hl["dense"], int(ex.gate_up_proj.shape[2]), st, l)
            if (ex is not None and isinstance(hl["dense"], dict))
            else None
        )
        hl["dense"] = None

        all_records = [list(r) for r, _, _ in dense_outs]
        all_stats = [dict(s) for _, s, _ in dense_outs]
        all_orig = [o for _, _, o in dense_outs]
        for oi, c_i in enumerate(ctxs):
            c_i.signs_done.update(r.key for r in all_records[oi] if isinstance(r, SignVector))

        all_o2: list[dict | None] = [None] * len(ctxs)
        if ex is not None:
            if layer is not None and hasattr(arch, "maybe_offload_experts_for_rounding"):
                arch.maybe_offload_experts_for_rounding(layer, l, where=f"layer {l}")
            try:
                exp_outs = (round_experts_multi if cds is None else cds.measured(round_experts_multi))(
                    ex, l, pfx, f"L{l}", "", calls, hl["experts"], ctxs, log,
                    tap_chunk=a.tap_chunk, chunks=store, shared_down_hout=shared_dn_hout,
                    prior_etap=prior_etap,
                    prior_etap_sig=(sig if prior_etap is not None else None),
                    prior_etap_apps=prior_etap_apps,
                    hall_path=hall_path,
                    n_workers_hint=n_workers_hint,
                    stats_acc=plan.stats,
                )
            finally:
                del shared_dn_hout
            for oi, (r2, s2, o2) in enumerate(exp_outs):
                all_records[oi] += r2
                all_stats[oi].update(s2)
                all_o2[oi] = o2
    finally:
        if store is not None and hasattr(store, "flush"):
            store.flush()

    # Commit EVERY secondary output atomically FIRST; primary L###.pt commits LAST so
    # primary L###.pt never exists before every secondary output's layer file is flushed.
    use_prepacked = not up_on
    for sec in plan.outputs:
        oi = sec.index + 1
        sec_layer_p = sec.work_dir / "layers" / f"{name}.pt"
        if use_prepacked:
            save_prepacked_source(sec_layer_p, all_records[oi], stats=all_stats[oi], names=file_names_hdr, write_sidecar=True)
        else:
            atomic_torch_save({"records": all_records[oi], "stats": all_stats[oi]}, sec_layer_p)
        if a.fingerprint:
            from fitq.convert.runtime.fingerprint import layer_fingerprint
            fp = layer_fingerprint(all_orig[oi], all_o2[oi], arch.dtype)
            atomic_write_json(sec.work_dir / "fp" / f"{name}.json", fp, indent=1, sort_keys=True)
        sec_st = state["also"][sec.index]
        sec_st["stats"].update(all_stats[oi])
        sec_st.setdefault("layers", {})[str(l)] = LayerStatus.ASSEMBLED.value

    nw_primary = commit_primary_fn(
        name, all_records[0], all_stats[0], all_orig[0], all_o2[0],
        use_prepacked=use_prepacked, layer_key=str(l), async_ok=False, on_committed=None,
    )
    return nw_primary


def _shared_mtp_stats(state: dict, st, shared_mtp: list[Path]) -> dict[str, Any]:
    """Return MTP tensor stats matching ``shared_mtp`` from primary ``state['stats']`` (falling back to ``MTP.pt``)."""
    if not shared_mtp:
        return {}
    drafting = getattr(st, "drafting", None)
    mtp_pfx = drafting.get("prefix") if isinstance(drafting, dict) else None
    if mtp_pfx:
        mtp_stats = {k: v for k, v in (state.get("stats") or {}).items() if k.startswith(mtp_pfx)}
        if mtp_stats:
            return mtp_stats
    mtp_path = shared_mtp[0]
    if mtp_path.is_file():
        saved = torch.load(mtp_path, map_location="cpu", weights_only=False)
        if isinstance(saved, dict):
            return dict(saved.get("stats") or {})
    return {}


def assemble_all_outputs(
    *,
    plan: MultiOutputPlan,
    assemble_fn,
    cleanup_fn,
    a,
    arch,
    st,
    tables: list[str],
    tbl_unique_leaf: bool,
    work: Path,
    tdir: Path,
    capd: Path,
    folder: Path,
    out: Path,
    todo: list[int],
    partial: bool,
    ends_too: bool,
    par: int,
    streams: dict,
    ctx: LayerCtx,
    choice: CodeChoice,
    rec: dict,
    role_choice: dict,
    width_choice: dict,
    mtp_choice,
    head_choice,
    prot,
    state: dict,
    save_state_fn,
    sig: str,
    model_id: dict,
    text: dict,
    cov: dict,
    model_sums,
    trim,
    precision: dict,
    hsrc,
    clock,
    dev: str,
    t0: float,
    chunk_store_cls,
    shared_chunk_store_cls,
    embedding_record,
    atomic_write_json,
    log,
    verify_prepacked: bool,
    hout_dir: Path | None,
    hout_internal: bool,
    ends: dict,
    on_done,
) -> None:
    """Assemble primary + all secondary FITQ 2.0 folders independently, verify all, then clean up work."""
    ensure_state_also(state, plan)
    if a.stop_before_write and dev != "cpu":
        log("rounding complete; stopping before the write (exit 4): rerun the same command with --device cpu")
        raise SystemExit(4)

    done_set = set(int(x) for x in (state.get("outputs_done") or []))
    carry_mode = plan.activation_carry
    n_tot = plan.num_outputs
    shared_mtp = [work / "layers" / "MTP.pt"] if (ends_too and arch.has_mtp and mtp_choice is not None) else []

    common_kw = dict(
        arch=arch, st=st, tables=tables, tbl_unique_leaf=tbl_unique_leaf,
        work=work, tdir=tdir, capd=capd, todo=todo, partial=partial, ends_too=ends_too,
        par=par, streams=streams, mtp_choice=mtp_choice, head_choice=head_choice,
        model_id=model_id, text=text, cov=cov, model_sums=model_sums, trim=trim,
        precision=precision, hsrc=hsrc, clock=clock, dev=dev, t0=t0,
        chunk_store_cls=chunk_store_cls, shared_chunk_store_cls=shared_chunk_store_cls,
        embedding_record=embedding_record, atomic_write_json=atomic_write_json, log=log,
        verify_prepacked=verify_prepacked, hout_dir=hout_dir, hout_internal=hout_internal,
        ends=ends, on_done=None, skip_work_cleanup=True,
    )

    if 0 not in done_set:
        assemble_fn(
            a=a, folder=folder, out=out, ctx=ctx, choice=choice, rec=rec,
            role_choice=role_choice, width_choice=width_choice, prot=prot,
            state=state, sig=sig,
            extra_meta={
                "multi_output": {
                    "role": "primary",
                    "index": 0,
                    "num_outputs": n_tot,
                    "activation_carry": carry_mode,
                }
            },
            **common_kw,
        )
        done_set.add(0)
        state["outputs_done"] = sorted(done_set)
        save_state_fn()
    else:
        with fitq_read(out) as verified:
            if not verified.tensors:
                raise RuntimeError(f"{out}: previously completed primary output has 0 tensors")
        log(f"multi-output: primary {folder} already assembled on resume (skipping)")

    shared_mtp_stats: dict[str, Any] | None = None
    for sec in plan.outputs:
        out_idx = sec.index + 1
        if out_idx not in done_set:
            if shared_mtp_stats is None:
                shared_mtp_stats = _shared_mtp_stats(state, st, shared_mtp)
            cleaning = getattr(a, "clean_dead", "none") != "none"
            mtp_stats = (torch.load(shared_mtp[0], weights_only=False).get("stats") or {}) if shared_mtp and cleaning else {}
            sec_stats = {**mtp_stats, **state["also"][sec.index]["stats"]}
            if shared_mtp_stats:
                sec_stats.update(shared_mtp_stats)
            sec_state = {
                "inputs": sec.sig_inputs,
                "stats": sec_stats,
                "hout": state["hout"],
                "phase": state.get("phase"),
            }
            sec_layer_files = [sec.work_dir / "layers" / f"L{l:03d}.pt" for l in todo] + shared_mtp
            assemble_fn(
                a=sec.args, folder=sec.folder, out=sec.out, ctx=sec.ctx, choice=sec.choice, rec=sec.rec,
                role_choice=sec.role_choice, width_choice=sec.width_choice, prot=sec.prot,
                state=sec_state, sig=sec.sig, layer_files=sec_layer_files,
                extra_meta={
                    "multi_output": {
                        "role": "secondary",
                        "index": out_idx,
                        "num_outputs": n_tot,
                        "activation_carry": carry_mode,
                    }
                },
                **common_kw,
            )
            done_set.add(out_idx)
            state["outputs_done"] = sorted(done_set)
            save_state_fn()
        else:
            with fitq_read(sec.out) as verified:
                if not verified.tensors:
                    raise RuntimeError(f"{sec.out}: previously completed secondary output has 0 tensors")
            log(f"multi-output: also-out[{sec.index}] {sec.folder} already assembled on resume (skipping)")

    if on_done is not None:
        on_done()

    run_write_procs = a.write_procs
    run_write_threads = a.write_threads
    if run_write_procs is None:
        for sec in plan.outputs:
            if sec.args.write_procs is not None:
                run_write_procs = sec.args.write_procs
                run_write_threads = sec.args.write_threads
                break

    from fitq.convert.runtime.preflight import collect_toolchain_metadata
    atomic_write_json(
        work / "run.json",
        dict(
            converter=converter_version(),
            deploy=deploy_record(),
            host=platform.node(),
            toolchain=collect_toolchain_metadata(),
            gpu=torch.cuda.get_device_name(0) if dev.startswith("cuda") else None,
            seconds_this_job=time.time() - t0,
            write_procs=run_write_procs,
            write_threads=run_write_threads if (run_write_procs is not None and run_write_procs > 1) else None,
            paths=dict(
                model=a.model, text=a.text, coverage=a.coverage,
                hout=a.hout or (str(work / "hout") if hsrc is not None else None),
                out=str(out),
                also_out=[str(sec.out) for sec in plan.outputs],
                work=str(work), transient=str(tdir),
            ),
            clock=clock.d,
            stats=state["stats"] | ends["stats"],
            multi_output={
                "num_outputs": n_tot,
                "activation_carry": carry_mode,
                "dedup": dict(plan.stats),
            },
        ),
        indent=1,
        default=str,
    )

    # Verify every secondary output is readable before letting cleanup remove work dir.
    extra_paths = []
    for sec in plan.outputs:
        if not sec.out.is_file() or sec.out.stat().st_size < 16:
            raise RuntimeError(f"{sec.out}: post-write verification failed; work dir {work} retained")
        with fitq_read(sec.out) as verified:
            if not verified.tensors:
                raise RuntimeError(f"{sec.out}: post-write verification failed (0 tensors); work dir {work} retained")
        extra_paths.append(sec.folder)
        if sec.spec.spec_path is not None:
            extra_paths.append(sec.spec.spec_path)

    cleanup_fn(
        out, folder, work, tdir,
        keep_work=(a.keep_work or getattr(a, "defer_work_cleanup", False) or partial or a.fingerprint),
        log=log, args=a, extra_paths=extra_paths,
    )


# ----------------------------------------------------------------------------------------------------------------------
# High-level fitq quantize / fitq convert integration helper
# ----------------------------------------------------------------------------------------------------------------------
def wire_quantize_also_out(
    a: argparse.Namespace,
    *,
    model_dir: Path,
    out_dir: Path,
    work_dir: Path,
    conv_argv: list[str],
    conv_stage: dict,
    stages: list[dict],
    gpus: list[str],
    error_cls,
) -> list[dict]:
    """Validate and wire ``--also-out`` through ``fitq.quantize`` stages without bloating ``quantize.py``."""
    raw = list(getattr(a, "also_out", None) or ())
    if not raw:
        return []
    if getattr(a, "low_disk", False):
        raise error_cls("--also-out cannot be combined with --low-disk-noresume")
    try:
        specs = parse_also_out_specs(raw, primary_out=out_dir, work=work_dir, model_dir=model_dir)
    except SystemExit as e:
        raise error_cls(str(e)) from None

    entries: list[dict] = []
    extra_flags: list[str] = []
    need_split_groups = False
    for sp in specs:
        if sp.kind == "width_map":
            assert sp.spec_path is not None
            try:
                groups, sha = wm.load(sp.spec_path)
            except SystemExit as e:
                raise error_cls(str(e)) from None
            has_split = any(".experts." in k and k.rsplit(".", 1)[-1] in ("gate_up", "down") and k.split(".")[-2].isdigit() for k in groups)
            if has_split:
                need_split_groups = True
            extra_flags += ["--also-out", f"{sp.folder}={sp.spec_path}"]
            entries.append({"out": str(sp.folder.resolve()), "kind": "width_map", "width_map_sha256": sha})
        else:
            assert sp.uniform_spec is not None
            extra_flags += ["--also-out", f"{sp.folder}={sp.uniform_spec}"]
            entries.append({"out": str(sp.folder.resolve()), "kind": "uniform", "spec": sp.uniform_spec})

    if need_split_groups and "--allow-split-groups" not in conv_argv:
        conv_argv.append("--allow-split-groups")
    conv_argv += extra_flags

    # Ensure standalone hout captures all dense linears needed by any secondary output (omit primary --width-map filter).
    for stg in stages:
        if stg.get("name") == "hout":
            av = list(stg.get("argv") or ())
            if "--width-map" in av:
                wi = av.index("--width-map")
                del av[wi : wi + 2]
                stg["argv"] = av
            mg = stg.get("multi_gpu")
            if isinstance(mg, dict):
                for sh in mg.get("shards") or ():
                    sav = list(sh.get("argv") or ())
                    if "--width-map" in sav:
                        wi = sav.index("--width-map")
                        del sav[wi : wi + 2]
                        sh["argv"] = sav

    # Forward --also-out (and --allow-split-groups) to multi-GPU lead + workers and keep lockstep (--pipeline 0).
    mg_conv = conv_stage.get("multi_gpu")
    if len(gpus) > 1 and isinstance(mg_conv, dict):
        def _patch_mg_argv(av: list[str], *, strip_pipeline: bool) -> list[str]:
            out_av = list(av)
            if strip_pipeline:
                cleaned: list[str] = []
                i = 0
                while i < len(out_av):
                    if out_av[i] == "--pipeline" and i + 1 < len(out_av):
                        i += 2
                        continue
                    cleaned.append(out_av[i])
                    i += 1
                out_av = cleaned
            if need_split_groups and "--allow-split-groups" not in out_av:
                out_av.append("--allow-split-groups")
            out_av.extend(extra_flags)
            return out_av

        if isinstance(mg_conv.get("lead"), dict) and isinstance(mg_conv["lead"].get("argv"), list):
            mg_conv["lead"]["argv"] = _patch_mg_argv(mg_conv["lead"]["argv"], strip_pipeline=True)
        if isinstance(mg_conv.get("workers"), list):
            for w in mg_conv["workers"]:
                if isinstance(w, dict) and isinstance(w.get("argv"), list):
                    w["argv"] = _patch_mg_argv(w["argv"], strip_pipeline=True)
    append_quantize_also_verify_stages(stages, entries)
    return entries


def append_quantize_also_verify_stages(stages: list[dict], also_entries: list[dict]) -> None:
    """Append an independent ``fitq.verify`` stage for every secondary output folder."""
    for idx, entry in enumerate(also_entries):
        stages.append({"name": f"verify_also_{idx}", "module": "fitq.verify", "argv": [entry["out"], "--write-sha256"]})
