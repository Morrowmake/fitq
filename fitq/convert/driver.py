# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Low-level FITQ 2.0 converter driver (for high-level end-to-end conversion, prefer ``fitq quantize``).

    python -m fitq.convert.driver --model DIR --text DIR --bits 0.5..6 --out FOLDER [--coverage DIR] [options]

Converts a Hugging Face safetensors checkpoint into a self-contained FITQ 2.0 model folder
(``fitq_manifest.json`` + ``.safetensors`` + byte-exact tokenizer, chat template, and config files), layer by layer
(one decoder layer on GPU at a time, calibration hidden states streamed on host disk).
Resumable: rerun the exact same command; changed inputs or options are refused loudly.

Per layer: (1) run the unquantized layer over calibration rows to collect input Hessians (and
routed-expert activations + optional coverage pool for MoE); (2) round every packed/plain8 linear
and routed expert with two-sided or one-sided block LDLQ; (3) save verified layer records.
After the decoder trunk: quantize the output head (plain 8-bit by default) and token embedding
(int8 rows by default), copy remaining exact tensors, and assemble the FITQ 2.0 output folder.
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import dataclasses
import gc
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
import types
from pathlib import Path

import torch

from fitq.convert.driver_workers import (
    CaptureShardCoordinator,
    ChunkStore as _BaseChunkStore,
    Pending,
    SharedChunkStore as _BaseSharedChunkStore,
    WorkerCoordinator,
    dense_stage_sharded as _dense_stage_sharded_impl,
    dense_stage_sharded_multi as _dense_stage_sharded_multi_impl,
    drain_dense_shards_block as _drain_dense_shards_block,
    enc_total as _enc_total_impl,
    load_dense_shard_inputs as _load_dense_shard_inputs,
    post_dense_shards as _post_dense_shards_impl,
    save_calls_file as _save_calls_file,
)
from fitq.convert.dense_io import AsyncLayerCommitter, cleanup_dense_shards, estimate_layer_raw_bytes
from fitq.convert.capture_accel import (
    DriverLayerPrefetcher,
    apply_affinity_worker_threads,
    compute_last_pool_layer,
    compute_trimmed_seq_len,
    discover_verified_route_counts,
    ensure_superbatch_proxy,
    get_affinity_cpu_count,
    infer_local_worker_ranks,
    pad_trimmed_output,
    plan_affinity_worker_threads,
    run_serial_capture_stream,
)
from fitq.convert.elastic_sched import ElasticScheduler
from fitq.convert.moe_pipe import (
    AsyncPartSaver,
    MoePipeClampLogger,
    drop_loop_state,
    estimate_moe_layer_calls_bytes,
    merge_loop_applications,
    save_loop_application,
    write_and_cleanup_layer_commit,
)
from fitq.convert.pipe_accel import (
    AsyncCaptureMerger,
    commit_moe_layer_parts,
    effective_moe_window,
    finish_pure_dense_layer,
    make_capture_idle_work,
    moe_dense_parts_ready,
    moe_layer_ready_with_dshards,
    publish_moe_tasks_maybe_dshards,
    resolve_moe_window_plan,
    run_bg_sharded_capture_and_publish,
    should_use_bg_capture_merge,
)
from fitq.convert.runner import arch_schedule_info, driver_device, free_cuda_mem, maths_dtype
from fitq.convert.runtime import capshard
from fitq.convert.runtime import prof
from fitq.convert.runtime.subprocess_orch import run_stage as _run_stage_subprocess
from fitq.format.codes import canonical_value
from fitq.convert.runtime.streamio import stream_reader, stream_writer
from fitq.convert.runtime.stream_budget import (
    build_serial_stream_receipts,
    reclaim_dead_parity_streams,
    record_committed_stream_state,
    resolve_cgroup_aware_stream_roots,
    should_reclaim_input_inflight,
    verify_active_streams_for_resume,
)
from fitq import __version__ as fitq_version
from fitq.convert.runtime.version import deploy_record, package_digest, package_hashes, version as converter_version

HERE = Path(__file__).resolve().parent


def _embed_int8row_batch(arch, emb_name: str, batch_ids: torch.Tensor) -> torch.Tensor:
    """Reconstruct only the unique rows of ``arch.embed_w`` referenced by ``batch_ids`` via ``int8_rows``
    (before any architecture-specific ``embed_norm``, ``embed_scale``, or carry packing in ``arch.embed``).

    Avoids materializing a full-vocabulary FP32+BF16 copy of ``embed_w`` while staying bit-identical to
    encoding the whole table first and calling ``arch.embed(batch_ids)``.
    """
    from fitq.format.tables import int8_rows

    emb_dev = arch.embed_w.device
    emb_dtype = arch.embed_w.dtype
    uniq, inv = torch.unique(batch_ids.reshape(-1), return_inverse=True)
    if uniq.numel() == 0:
        small_w = arch.embed_w[:0]
    else:
        sub_w = arch.embed_w.index_select(0, uniq.to(emb_dev))
        _, recon = int8_rows(emb_name, sub_w, need_record=False)
        small_w = recon.to(emb_dev, emb_dtype)
        del sub_w, recon
    remapped = inv.reshape(batch_ids.shape).to(batch_ids.device)
    w0, arch.embed_w = arch.embed_w, small_w
    try:
        return arch.embed(remapped)
    finally:
        arch.embed_w = w0
ROOT = HERE.parents[1]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


class Budget(Exception):
    pass


def resolve_moe_cover_stop_at(moe_cover_n: int | None, coverage: str | None, d_in: int) -> int:
    """Resolve per-expert coverage token floor ``stop_at`` for MoE calibration capture.

    Explicit ``--moe-cover-n N`` always wins. Otherwise uses ``2 * d_in`` (matching ``layer.py``'s
    shrink-blend constant ``covN = 2 * D``), with a 256-token floor under ``--coverage auto`` so
    real models (``d_in >= 256``) never stop prematurely at 256 while tiny synthetic models keep >= 256.
    """
    if moe_cover_n is not None:
        return int(moe_cover_n)
    target = 2 * int(d_in)
    return max(256, target) if coverage == "auto" else target

from fitq.convert.assembly import (
    _cleanup_work_after_verify, _reclaim_pre_assembly_scratch, assemble_and_write, encode_tables,
    estimate_planned_fitq_bytes, preflight_disk_advisory, prune_internal_hout_file, table_key,
    teardown_auto_shm_streams,
)
from fitq.convert.cli_args import (
    CHUNKING, CODE_OPTS, DEFAULTS, END_NAMED, FIXED, KIND_DEFAULTS, MAX_BATCH_TOKENS, MOE_KEEP_10,
    REFERENCE_OPTS, _bits_arg, _mtp_ctx, _positive_int_arg, apply_model_recipe, banner,
    check_mtp_experts_present, code_set_of, effective_hout_experts, effective_moe_experts,
    effective_moe_keep, ends_choice, ends_value, exact_stored, fp32_ieee, hout_expect, kind_defaults,
    layer_set, model_defaults, parser, recipe_of, resolve_auto_calib_bs, resolve_long_bs,
    resolve_mtp, resolve_mtp_choices, role_checks, role_choices, role_code_table, vision_record,
)
from fitq.convert.runtime.workers import (
    PLACEMENT, RECORDING, WORKER_EXIT_PHASES, WORKERS_DIR, LayerStatus, RunPhase, RunRole, Stream,
    TaskStatus, check_placement, claim_file, claim_owner, file_tensor, floor_shortfalls, is_claimable,
    lead_may_claim, live_workers, load_dense_task, parse_floor, pid_alive, pipeline_wait, proc_start,
    record_layer, recording_manifest, registered_since, resolve_run_role, restore_layer_stats, same_obj,
    save_dense_task, save_part, stream_roots, task_status, unallocated, worker_beat,
)


def _resolve_default_tap_chunk(a, st, argv, *, total_vram_bytes: int | None = None, log_fn=None) -> None:
    """Auto-cap default MoE ``--tap-chunk`` (64 -> 32 -> 16 -> 8) when tap/round VRAM would crowd the GPU,
    and keep ``expert_chunk`` aligned when ``tap_chunk`` divides ``expert_chunk`` (e.g. 8)."""
    from fitq.convert.families._common import auto_cap_moe_tap_chunk, cuda_total_vram_bytes, read_moe_dims

    given = list(sys.argv[1:] if argv is None else argv)
    explicit = any(g == "--tap-chunk" or g.startswith("--tap-chunk=") for g in given)
    if getattr(st, "moe", False) and not explicit:
        d_moe, i_moe = read_moe_dims(Path(a.model), st)
        vram_b = cuda_total_vram_bytes(a.device) if total_vram_bytes is None else total_vram_bytes
        if d_moe > 0 and i_moe > 0 and vram_b:
            capped = auto_cap_moe_tap_chunk(a.tap_chunk, d_moe, i_moe, vram_b)
            if capped < a.tap_chunk:
                if log_fn is not None:
                    log_fn(
                        f"[tap-chunk] auto-capped default --tap-chunk {a.tap_chunk} -> {capped} "
                        f"for MoE D={d_moe}, I={i_moe} on {vram_b / (1 << 30):.1f} GiB GPU"
                    )
                a.tap_chunk = capped
    if 0 < a.tap_chunk < a.expert_chunk and (a.expert_chunk % a.tap_chunk) == 0:
        a.expert_chunk = a.tap_chunk


def main(argv=None):
    """CLI entry for the low-level FITQ converter driver."""
    from fitq.convert.enc.pmvit import encode_cpu_tiles_on_metal
    try:
        return _main(argv)
    finally:
        encode_cpu_tiles_on_metal(False)


def _main(argv=None):
    a = parser().parse_args(argv)
    a.device = driver_device(a.device)
    if getattr(a, "low_disk", False) and a.keep_work:
        raise SystemExit(
            "--low-disk-noresume and --keep-work are mutually exclusive: --low-disk-noresume deletes layer checkpoints during final assembly"
        )
    if (Path(a.model) / "TRIM.json").exists() and (a.record_to or a.round_from or a.layers or a.with_ends
                                                   or a.dense_only):
        raise SystemExit("cut checkpoint (TRIM.json): a whole run only (no --record-to / --round-from / --layers / "
                         "--with-ends / --dense-only)")
    from fitq.format.codes import parse_bits, set_snapshot
    set_snapshot(code_set_of(a))
    if getattr(a, "starts", None) is None:
        a.starts = 1
    try:
        a.bits = parse_bits(a.bits, snapshot=code_set_of(a))
    except ValueError as e:
        raise SystemExit(f"--bits: {e}") from None
    _thr_plan = apply_affinity_worker_threads(
        plan_affinity_worker_threads(
            a.threads, a.read_threads,
            local_ranks=infer_local_worker_ranks(a, Path(a.work) if a.work else None),
        ),
        log_fn=log,
    )
    a.threads, a.read_threads = _thr_plan.torch_threads, _thr_plan.read_threads
    precision = fp32_ieee()
    from fitq.convert.runtime.compat import configure_unified_cuda_allocator, release_unified_cuda_cache
    configure_unified_cuda_allocator(a.device, stage="convert", log_fn=log)
    from fitq.convert.families import load_arch
    from fitq.convert.settings import for_model
    st = for_model(a.model, a.model_settings)
    apply_model_recipe(a, st, argv)
    kind_defaults(a, st, argv)
    resolve_mtp(a, st, argv)
    from fitq.convert.runtime.atomic import atomic_torch_save, atomic_write_json
    from fitq.convert.capture import (ExpertRecorder, HessianHooks, UpstreamTap, _mm32, accumulate_loop_etap,
                          cover_summary, drop_spill, format_coverage_warning, load_calls, merge_results, spill_dir)
    from fitq.format.codes import CodeChoice, default_code, resolve_effort
    from fitq.convert.runtime.build import sources as kernel_sources
    from fitq.format.hadamard import Rotations
    from fitq.convert.layer import LayerCtx, plan_expert_tap_chunks, round_dense, round_experts, shared_down_hout_from_dense
    from fitq.format.records import PackedTensor, Plain8Tensor, SignVector, stored_record_bytes
    from fitq.convert.sources import HoutSource, InputError, load_coverage, load_long_text, load_text, load_valid_mask, ids_sha256
    # the stored matrices (progress counts their weights)
    from fitq.format.writer import PrepackedRecord
    stored = (PackedTensor, Plain8Tensor, PrepackedRecord)
    for k in FIXED:   # constants of the recipe, recorded with the options (no switch)
        setattr(a, k, DEFAULTS[k])
    _resolve_default_tap_chunk(a, st, argv, log_fn=log)
    if a.tap_chunk < 1 or a.tap_chunk % a.expert_chunk:   # part keys (finish_layer, workers): whole parts per tap
        raise SystemExit(f"--tap-chunk {a.tap_chunk}: a positive multiple of the {a.expert_chunk} experts of a part")

    from fitq.convert import clean_dead_shares, dead_neurons, expert_fired, multi_output as _mo
    from fitq.format.container import FILE_EXT, MANIFEST_NAME, SAFETENSORS_EXT
    folder = Path(a.out)
    if folder.suffix in (FILE_EXT, SAFETENSORS_EXT) or (folder.exists() and not folder.is_dir()):
        raise SystemExit(f"--out is the model folder (it gets {MANIFEST_NAME} and the tokenizer / config files), "
                         f"got {folder}")
    out = folder / MANIFEST_NAME
    from fitq.convert.runtime import low_disk
    work = Path(a.work) if a.work else folder.with_name(folder.name + ".work")
    clean_dead_shares.check_options(a)   # bad --clean-dead* values, a share file that is none: before the work folder
    also_specs = _mo.init_multi_output_startup(a, folder, out, work)
    work.mkdir(parents=True, exist_ok=True)
    a.work_dir = str(work)
    # a card worker registers at once (<work>/workers), before its minutes of loading: the pipelined lead leaves open
    # work to live, recently active workers, loading ones included (lead_may_claim)
    registered = bool(a.worker)
    if registered:
        worker_beat(work, T0)
    if prof.ON:   # FITQ_CONV_PROF: every process's section times at exit (workers too), the lead's also per layer
        atexit.register(prof.dump, work / "prof" / f"{'worker' if a.worker else 'lead'}_{os.getpid()}.json")
    tdir = Path(a.transient) if a.transient else work   # transient layer data (--transient)
    tdir.mkdir(parents=True, exist_ok=True)
    from fitq.budget.sens_chunk import warn_if_convert_paths_on_fuse
    warn_if_convert_paths_on_fuse(
        model=a.model, out=folder, work=work, transient=(tdir if a.transient else None), log_fn=log,
    )
    # the recorded expert calls and dense tasks: <transient>/capture, or a recording (--record-to / --round-from)
    capd = Path(a.record_to or a.round_from) if (a.record_to or a.round_from) else tdir / "capture"
    if a.record_to and a.round_from:
        raise SystemExit("--record-to and --round-from are exclusive (record once, then round from the recording)")
    if (a.record_to or a.round_from) and (not a.layers or a.with_ends
                                          or (a.dense_only and not a.round_from)):
        raise SystemExit("--record-to / --round-from requires --layers (no --with-ends; --dense-only only "
                         "with --round-from: a layer's dense parts rounded from its recorded statistics, experts kept)")
    if a.record_to and (not a.capture_spill or (a.worker and a.capture_shards < 2)):
        raise SystemExit("--record-to: needs --capture-spill (the calls go to the recording as shards); one process "
                         "records (no --worker), or with --capture-shards K > 1 the lead and --worker processes that "
                         "take capture slices only")
    try:
        base_code = a.code or default_code(a.bits)
        choice = CodeChoice(base_code, resolve_effort(base_code, a.effort), None, a.kernel,
                            snapshot=a.format, starts=getattr(a, "starts", 1))
    except ValueError as e:
        raise SystemExit(f"--code / --bits / --effort: {e}") from None
    if abs(float(choice.bits_per_weight) - float(a.bits)) > 1e-6:
        raise SystemExit(f"--code {choice.name} is a {choice.bits_per_weight}-bit code, --bits is {a.bits}")
    if a.vision == "int8":
        a.vision = "plain8"
    if a.table == "int8":
        a.table = "int8row"
    if a.embedding == "int8":
        a.embedding = "int8row"
    mtp_choice, mtp_experts_choice = resolve_mtp_choices(a)
    head_choice = ends_choice("head", a.head, a.kernel, starts=getattr(a, "starts", 1))
    head_choice = None if head_choice == "plain8" else head_choice
    a.table_choice = ends_choice("table", a.table, a.kernel, starts=getattr(a, "starts", 1))
    a.embedding_choice = ends_choice("embedding", a.embedding, a.kernel, starts=getattr(a, "starts", 1))
    role_choice = role_choices(a, choice, st)
    rec = recipe_of(a, choice, st)
    banner(rec)
    dev = a.device
    arch = load_arch(
        a.model, dev, maths_dtype(dev), settings=st, offload_experts=a.offload_experts,
        offload_expert_chunk=a.offload_expert_chunk, expert_source=a.expert_source, tap_chunk=a.tap_chunk,
    )
    arch.offload_log = log
    check_mtp_experts_present(arch, st, mtp_experts_choice)
    if a.read_threads < 0:
        raise SystemExit(f"--read-threads {a.read_threads}: 0 (one thread) or more")
    if a.read_threads:
        from concurrent.futures import ThreadPoolExecutor
        arch.read_pool = ThreadPoolExecutor(max_workers=a.read_threads, thread_name_prefix="ck-read")
    role_checks(a, bool(arch.moe))
    up_on = bool(a.upstream_lambda or a.upstream_rho)
    # looped layers (fitq.convert.families.inkling2: one weight set applied several times per token): the driver iterates the
    # schedule's APPLICATIONS (layer, pass); a layer's input statistics and expert calls are summed over its
    # applications and it is rounded once, after its last one (loop_merge). The stream between applications carries
    # the ORIGINAL model's states (as between layers): a later application cannot see its own layer quantised (it is
    # rounded only after its last application), and every earlier layer's output is the original one, as everywhere in
    # this driver. Every other code path: no schedule (or the trivial one) = one application per layer, the same loop.
    sched_info = arch_schedule_info(arch)
    sched = sched_info.sched
    looped = sched_info.is_looped
    if looped:
        bad = [s for s, on in (("--pipeline", a.pipeline), ("--record-to", a.record_to),
                               ("--round-from", a.round_from),
                               ("upstream error correction", up_on), ("--layers", a.layers)) if on]
        if bad:
            raise SystemExit(f"{st.name}: looped layers ({len(sched)} applications of {arch.n_layers} layers) are "
                             f"not built for: {', '.join(bad)}")
    from fitq.convert.protect import plan as protect_plan
    prot = protect_plan(a, arch, choice, role_choice, mtp_choice, head_choice, a.table_choice, a.embedding_choice,
                        log=log, mtp_experts_choice=mtp_experts_choice)
    if prot is None:
        log(f"protect off: the model settings {st.name} have no protect constants (no would-protect log)")
    else:
        if prot.mode != "off":   # recorded only when on: --protect off keeps the files (and signatures) before the rule
            rec["protect"] = prot.record()
        _pbase = prot.tiny_base_bytes if prot.tiny_base_bytes is not None else prot.file_bytes
        _pbase_s = (f", GPU protect base {_pbase / 1e9:.2f} GB" if int(_pbase) != int(prot.file_bytes) else "")
        log(f"protect {prot.mode}: file estimate {prot.file_bytes / 1e9:.2f} GB{_pbase_s}, tiny < {prot.tensor_frac:g} per "
            f"tensor or < {prot.role_frac:g} per role, floor {prot.floor_bits}-bit when usage >= {prot.bulk_factor:g} x "
            f"bulk {prot.bulk_share:.4f}" + (" (auto)" if prot.mode == "auto" else "")
            + (f"; tiny test skips roles {','.join(prot.tiny_exempt)} (--protect-tiny-exempt)" if prot.tiny_exempt
               else ""))
    from fitq.convert.widthmap import plan as width_plan, record as width_record, units as width_units
    width_choice = width_plan(a, arch.ck, choice, role_choice, log)
    if prot is not None and width_choice and prot.map_wins(width_choice, width_units(arch.ck), arch.ck):
        if prot.mode != "off":   # the width map wins over the floor: recipe.protect.map_below_floor
            rec["protect"] = prot.record()
        log(f"protect: the width map keeps {len(prot.map_below)} every-token tensor(s) below the {prot.floor_bits}-bit "
            f"floor (map wins): {', '.join(prot.map_below[:6])}{' ...' if len(prot.map_below) > 6 else ''}")
    from fitq.format.tables import rows_refusal   # row shapes a row kind cannot hold: refused here, not after the decoder layers
    # the embedding record is used by every run (a partial run's layer-0 input too); table rows only when the run
    # writes the ends (a --layers run without --with-ends never encodes them)
    tables_out = not layer_set(a.layers, arch.n_layers)[1] or a.with_ends
    rows_bad = [f"{opt} {getattr(c, 'name', c)}: {k} {why}"
                for opt, c, names in (("--embedding", a.embedding_choice, [st.embedding_name]),
                                      ("--table", a.table_choice,
                                       [k for k in sorted(arch.ck.map) if st.classify(k)[0] == "table"]
                                       if tables_out else []))
                if c not in ("exact", "int8row")   # int8row: any row length
                for k in names if (why := rows_refusal(arch.ck.info(k)["shape"][-1], c))]
    if rows_bad:
        raise SystemExit("; ".join(rows_bad[:4]) + (f" (+{len(rows_bad) - 4} more)" if len(rows_bad) > 4 else ""))
    if head_choice not in ("int8row", "exact") and tables_out:
        hshape = arch.ck.info(arch.head_name)["shape"]
        if len(hshape) >= 2 and (int(hshape[0]) % 16 != 0 or int(hshape[1]) % 16 != 0):
            hlbl = "plain8" if head_choice is None else getattr(head_choice, "name", head_choice)
            raise SystemExit(
                f"--head {hlbl}: {arch.head_name} shape {tuple(hshape)} is not divisible by 16 "
                f"(required for plain8/packed codes); use --head int8row or --head exact"
            )
    from fitq.convert.widthmap import lowbit_weights
    nlow = lowbit_weights(arch.ck, choice, role_choice, width_choice,
                          ends={"mtp": mtp_choice,
                                "mtp_experts": (mtp_experts_choice if mtp_experts_choice is not None else mtp_choice),
                                "mtp_fc": mtp_choice, "head": head_choice,
                                "table": a.table_choice, "embedding": a.embedding_choice})
    if nlow:
        log(f"< 3-bit weights in this run: {nlow / 1e9:.3f}e9")
    if a.width_map:   # in the recipe, so in the signature
        rec["width_map"]["choices"] = width_record(width_choice, width_units(arch.ck), st)
    ids, text = load_text(a.text, a.model, row_len=a.row_len)
    _prev_cbs = int(a.calib_bs)
    resolve_auto_calib_bs(a, int(ids.shape[1]), argv, st=st, log_fn=log)
    if int(a.calib_bs) != _prev_cbs:
        rec["calib_bs"] = int(a.calib_bs)
        if int(a.calib_bs) != int(model_defaults(st)["calib_bs"]):
            rec.setdefault("deviations", {})["calib_bs"] = int(a.calib_bs)
    if a.calib_bs * int(ids.shape[1]) > MAX_BATCH_TOKENS:
        raise SystemExit(f"--calib-bs {a.calib_bs} x rows of {int(ids.shape[1])} tokens = {a.calib_bs * int(ids.shape[1])} "
                         f"tokens per forward batch > {MAX_BATCH_TOKENS} (today's 8 x 2,048 = 16,384; measured on a 64 GB "
                         f"card at 16,384): give --calib-bs {max(1, MAX_BATCH_TOKENS // int(ids.shape[1]))} or less")
    if a.calib_n is not None:
        calib_n = a.calib_n
    elif arch.moe and a.coverage == "auto" and text.get("base_rows"):
        calib_n = int(text["base_rows"])
    else:
        calib_n = int(ids.shape[0])
    if calib_n > ids.shape[0]:
        raise SystemExit(f"--calib-n {calib_n} > {ids.shape[0]} text rows")
    base = ids[:calib_n]
    pool, cov = (load_coverage(a.coverage, text, ids, calib_n, a.model) if arch.moe
                 else (ids[:0], {"kind": "dense model"}))
    if arch.moe:
        extra = max(0, int(round((a.moe_cover_cap - 1.0) * calib_n)))
        pool = pool[:extra]
        cov["rows_cap"] = extra
    elif a.coverage is not None:
        raise SystemExit("--coverage is for MoE models only")
    valid_mask_all = load_valid_mask(a.text, ids, text) if a.text is not None else None
    if valid_mask_all is not None and bool(valid_mask_all.all().item()):
        valid_mask_all = None
    base_vm = valid_mask_all[:calib_n].contiguous() if valid_mask_all is not None else None
    pool_vm = None
    if pool.shape[0]:
        if a.coverage in ("auto", "legacy-tail"):
            pool_vm = valid_mask_all[calib_n:calib_n + pool.shape[0]].contiguous() if valid_mask_all is not None else None
        elif a.coverage and a.coverage != "none":
            pvm = load_valid_mask(a.coverage, pool)
            pool_vm = None if (pvm is None or bool(pvm.all().item())) else pvm
    if base_vm is not None:
        n_act, n_tot = int(base_vm.sum().item()), int(base_vm.numel())
        log(f"valid_mask: {100.0 * n_act / max(1, n_tot):.1f}% active tokens ({n_act:,}/{n_tot:,}, padded {n_tot - n_act:,}) across {calib_n} base rows")
    long_ids, long_vm = load_long_text(a.text, text) if a.text is not None else (None, None)
    long_bs = resolve_long_bs(int(long_ids.shape[1]), a.calib_bs, device=dev) if long_ids is not None else 1
    if long_ids is not None:
        l_act = int(long_vm.sum().item()) if long_vm is not None else int(long_ids.numel())
        log(f"long_context calibration pass: {int(long_ids.shape[0])}x{int(long_ids.shape[1])} rows "
            f"(active={l_act:,} tokens, batch_size={long_bs})")
    arch.configure_sequence_length(max(int(t.shape[1]) for t in (base, pool, long_ids) if t is not None))
    from fitq.convert.cli_args import effective_rot_in_max
    from fitq.format.hadamard import DEFAULT_SHARDED_ROT_IN_MAX, validate_rot_in_sharded_max
    a.rot_in_max = effective_rot_in_max(a)
    if getattr(a, "single_node", False):
        a.rot_in_sharded_max = None
    else:
        a.rot_in_sharded_max = validate_rot_in_sharded_max(getattr(a, "rot_in_sharded_max", DEFAULT_SHARDED_ROT_IN_MAX))
    rots = Rotations(a.seed, dev, a.rot_in_max, a.rot_out_max, tp_div=1, tp_spec=st.caps.tp_spec, max_block_in_sharded=a.rot_in_sharded_max)

    # ---- signature of everything that determines the result (content hashes only: no machine path, SPEC Q9)
    from fitq.convert.sources import pathfree
    model_id = arch.identity()
    trim = getattr(arch, "trim", None)   # a cut checkpoint (TRIM.json; fitq.convert.families.glm5n): an engine-check file, not the model
    if (Path(a.model) / "TRIM.json").exists() and not trim:
        raise SystemExit(f"{a.model}: TRIM.json, but code path {type(arch).__name__} has no cut-checkpoint support")
    if trim:
        log(f"CUT CHECKPOINT (TRIM.json): trunk = layers 0-{trim['layers'] - 1} of {trim['of']}; drafting layer "
            f"{trim['of'] if trim['mtp'] else 'none'}, head and output statistics on layer {trim['layers'] - 1}'s "
            f"output: an engine-check file, NOT the model (meta.trim)")
    if not a.worker:
        from fitq.convert.runtime.build import start_background_prebuild
        start_background_prebuild(dev, log=log)
    t_sum = time.time()
    _sha_threads = int(a.threads) if a.worker else max(int(a.threads), min(16, get_affinity_cpu_count()))
    model_files = arch.ck.files_sha256(work / "model_files.json", _sha_threads)
    log(f"weight files: sha256 of {len(model_files)} files ({time.time() - t_sum:.0f}s)")
    model_sums = None
    from fitq.convert.sources import _mask_sha256
    from fitq.text.kl_mask import kl_mask_sha256 as _kl_mask_sha256, load_or_infer_kl_mask as _load_or_infer_kl_mask
    _hout_kl_mode = getattr(a, "hout_kl_mask", "auto")
    _exp_km = None
    if a.rounding != "onesided" and _hout_kl_mode == "auto":
        _exp_km, _ = _load_or_infer_kl_mask(a.text, base, model_dir=a.model)
    _exp_vm = load_valid_mask(a.text, base, text) if (a.rounding != "onesided" and a.text is not None) else None
    if _exp_vm is not None and bool(_exp_vm.all().item()):
        _exp_vm = None
    _exp_ds = None
    _exp_km_sha = _kl_mask_sha256(_exp_km) if _exp_km is not None else None
    _exp_vm_sha = _mask_sha256(_exp_vm) if _exp_vm is not None else None
    _exp_dw_sha = None

    sig_inputs = dict(recipe=rec, code=choice.describe(), kernels=kernel_sources(),
                      package={"version": fitq_version, "sha256": package_digest()},
                      precision=precision,
                      mtp_code=(mtp_choice.describe() if isinstance(mtp_choice, CodeChoice) else (mtp_choice if mtp_choice == "plain8" else None)),
                      **({"mtp_experts_code": mtp_experts_choice.describe() if isinstance(mtp_experts_choice, CodeChoice) else mtp_experts_choice}
                         if mtp_experts_choice is not None else {}),
                      **({"role_codes": {r: c if isinstance(c, str) else c.describe()
                                         for r, c in sorted(role_choice.items())}}
                         if role_choice else {}),   # --role-code only: default runs keep their signature
                      head_code=(head_choice.describe() if isinstance(head_choice, CodeChoice) else head_choice),
                      table_code=(a.table_choice.describe() if isinstance(a.table_choice, CodeChoice) else None),
                      **({"embedding_code": a.embedding_choice.describe()}   # --embedding CODE only
                         if isinstance(a.embedding_choice, CodeChoice) else {}),
                      model=model_id, model_files=model_files, text=pathfree(text), coverage=pathfree(cov),
                      calib_n=calib_n, mode="streamed", chunk_layers=None,
                      **({"dtype": str(arch.dtype)} if arch.dtype != torch.bfloat16 else {}),   # bf16 (CUDA) keeps its signature
                      **({"hout_kl_mask_sha256": _exp_km_sha} if _exp_km_sha is not None else {}),
                      **({"hout_valid_mask_sha256": _exp_vm_sha} if _exp_vm_sha is not None else {}),
                      **({"hout_domain_weight_sha256": _exp_dw_sha} if _exp_dw_sha is not None else {}),
                      **({"hout_kl_mask_mode": _hout_kl_mode} if _hout_kl_mode != "auto" else {}),
                      **({"capture_shards": a.capture_shards}   # --capture-shards K > 1 only: fitq.convert.runtime.capshard
                         if a.capture_shards > 1 else {}),
                      torch=torch.__version__, transformers=__import__("transformers").__version__)
    # --record-to / --round-from must agree on the capture inputs and row layout.
    rec_inputs = json.loads(json.dumps(dict(
        model=model_id, model_files=model_files, text=pathfree(text), coverage=pathfree(cov), calib_n=calib_n,
        precision=precision, dtype=str(arch.dtype), torch=torch.__version__,
        transformers=__import__("transformers").__version__,
        recipe={k: rec.get(k) for k in ("calib_bs", "moe_cover_cap", "moe_cover_n")},
        position_weights=rec.get("deviations", {}).get("position_weights")), default=str))
    from fitq.convert.length_batches import capture_base
    capture_ids, capture_vm = capture_base(base, base_vm, a, sig_inputs, rec_inputs)
    if (a.record_to or a.round_from) and up_on:
        raise SystemExit("--record-to / --round-from: the correction (--upstream-lambda / --upstream-rho) needs each "
                         "layer's rounded dense part during the forward; record with it off")
    if a.round_from:
        man = recording_manifest(capd)
        if man is None:
            raise SystemExit(f"--round-from {capd}: no recording there ({RECORDING} missing)")
        if man["inputs"] != rec_inputs:
            diff = sorted(k for k in rec_inputs if man["inputs"].get(k) != rec_inputs[k])
            raise SystemExit(f"--round-from {capd}: recorded from other inputs than this run's: {diff}")
        sig_inputs["recording"] = dict(inputs_sha256=hashlib.sha256(json.dumps(
            man["inputs"], sort_keys=True).encode()).hexdigest(), converter=man["converter"])
    multi_plan = _mo.resolve_multi_output_plan(
        also_specs, a=a, arch=arch, st=st, work=work, primary_choice=choice, primary_role_choice=role_choice,
        primary_sig_inputs=sig_inputs, mtp_choice=mtp_choice, mtp_experts_choice=mtp_experts_choice,
        head_choice=head_choice, up_on=up_on, log=log)
    _layer_done = (lambda j: _mo.all_layer_files_exist(work, multi_plan, j)) if multi_plan else (lambda j: (work / "layers" / f"L{j:03d}.pt").exists())
    sig = hashlib.sha256(json.dumps(sig_inputs, sort_keys=True, default=str).encode()).hexdigest()
    role = resolve_run_role(a)
    state_p = work / "state.json"
    state = {
        "sig": sig,
        "next": 0,
        "parity": 0,
        "phase": RunPhase.HOUT.value,
        "layers": {},
        "head_done": False,
        "stats": {},
        "coverage": {},
        "hout": None,
    }
    if role == RunRole.WORKER and not state_p.exists():
        raise SystemExit(f"--worker: no conversion in {work} (start the lead with --expert-workers first)")
    if (a.write_procs is not None and a.write_procs < 1) or a.write_threads < 1:
        raise SystemExit(f"--write-procs {a.write_procs} --write-threads {a.write_threads}: each at least 1")
    resumed = False
    if state_p.exists():
        resumed = True
        old = json.loads(state_p.read_text())
        if old["sig"] != sig:
            new_in, old_in = json.loads(json.dumps(sig_inputs, default=str)), old.get("inputs", {})
            diff = {k: "differs" for k in {**old_in, **sig_inputs} if json.dumps(old_in.get(k), sort_keys=True, default=str)
                    != json.dumps(sig_inputs.get(k), sort_keys=True, default=str)}
            raise SystemExit(f"--work {work} was written by another configuration / converter version: {diff}")
        old_had_phase = "phase" in old
        state.update(old)
        if not old_had_phase:
            state["phase"] = RunPhase.TRUNK.value
        state.setdefault("layers", {})
        state.setdefault("head_done", False)
        log(f"resuming at layer {state['next']} (phase {state['phase']})")
    from fitq.convert.runtime import carry
    from fitq.convert.runtime.sidecar import open_carry_streams, select_carry_storage
    sidecar_mode = select_carry_storage(
        state, arch, resumed=resumed, looped=looped, up_on=up_on, keep_work=bool(a.keep_work),
        has_layers=bool(a.layers), record_to=bool(a.record_to), round_from=bool(a.round_from),
        stream_dirs=bool(a.stream_dirs),
    )
    state["inputs"] = json.loads(json.dumps(sig_inputs, default=str))
    def save_state():
        atomic_write_json(state_p, state)

    def set_phase(ph: RunPhase) -> None:
        state["phase"] = ph.value
        if role != RunRole.WORKER:
            save_state()

    def _head_is_done() -> bool:
        if state.get("head_done"):
            return True
        hd_p = work / "layers" / "HEAD.done"
        if not hd_p.is_file():
            return False
        try:
            d_hd = json.loads(hd_p.read_text())
            return bool(d_hd.get("done")) and d_hd.get("sig") == sig
        except (OSError, ValueError, TypeError):
            return False

    shared_expert_store = None
    shared_experts_shm_dir = None
    _est_shared_ex_b = 0
    _shx_shm_slots = max(2, int(a.pipeline) + 1) if a.pipeline else 2
    if (
        arch.moe
        and (a.expert_workers or a.worker or a.capture_shards > 1)
        and a.offload_experts != "never"
    ):
        from fitq.convert.runtime.ux import (
            collect_resumable_shm_paths as _resumable_shm,
            reap_stale_fitq_shm as _reap_shm,
            register_shm_cleanup_path as _reg_shm,
        )
        from fitq.convert.shared_experts import (
            SharedExpertPrepopulator,
            estimate_layer_expert_bytes,
            resolve_shared_experts_store,
        )

        if not a.worker:
            _reap_shm(preserve=_resumable_shm(work, tdir))
        _est_shared_ex_b = estimate_layer_expert_bytes(arch)
        shared_expert_store, shared_experts_shm_dir = resolve_shared_experts_store(
            tdir=tdir,
            work=work,
            sig=sig,
            est_layer_bytes=_est_shared_ex_b,
            is_worker=bool(a.worker),
            pipeline_slots=_shx_shm_slots,
            log=log,
        )
        _shx_prepop = None
        if shared_expert_store is not None:
            arch.configure_shared_experts(shared_expert_store)
            if not a.worker:
                if not a.record_to:
                    _shx_prepop = SharedExpertPrepopulator(
                        arch, shared_expert_store, est_layer_bytes=_est_shared_ex_b, log=log,
                    )
                    atexit.register(_shx_prepop.close)
                atexit.register(shared_expert_store.cleanup)
                if shared_experts_shm_dir is not None:
                    _reg_shm(shared_experts_shm_dir, cleanup_cb=shared_expert_store.cleanup)
    else:
        _shx_prepop = None

    if role != RunRole.WORKER:
        state["lead_boot"] = f"{os.getpid()}:{time.time():.6f}"
        save_state()
    L = arch.n_layers
    todo, partial = layer_set(a.layers, L)
    dead = expert_fired.start(log, work, todo, man["layers"] if role == RunRole.LEAD_ROUND_FROM else {}, resumed=resumed, quiet=not a.record_to)
    if resumed and role == RunRole.LEAD_CONVERT and a.expert_workers and arch.moe:
        from fitq.convert.moe_pipe import recover_missing_captures
        recover_missing_captures(work, capd, todo, state, save_state, log, shard_root=tdir / "capshard")
    reuse_chunks = (getattr(a, "low_disk", False) and not partial and not a.fingerprint
                    and not a.round_from and not a.record_to and not a.stop_before_write)
    low_disk.active(work, sig, reuse_chunks)
    from fitq.convert.runtime.clock import Clock
    clock = Clock(work, dict(model=Path(a.model).name, moe=bool(arch.moe), bits=a.bits, code=choice.name,
                             effort=choice.effort, layers_total=len(todo)), dev, T0)
    atexit.register(clock.save)

    # ---- output statistics
    ends_too = not partial or a.with_ends
    need_mtp_hout = bool(ends_too and arch.has_mtp and mtp_choice is not None
                         and not a.dense_only and role != RunRole.LEAD_RECORD)
    assembled_layers = {l for l in todo if _layer_done(l)}
    mtp_assembled = (work / "layers" / "MTP.pt").exists()
    all_hout_assembled = (len(assembled_layers) == len(todo)) and (not need_mtp_hout or mtp_assembled)
    rows_text = {"text_id": text.get("text_id"), "ids_sha256": text["ids_sha256"], "rows": calib_n,
                 "base_ids_sha256": ids_sha256(base)}
    hdir: Path | None = None
    hout_internal = False
    _fh_no_mtp = False
    if a.rounding == "onesided":
        if a.hout:
            raise SystemExit("--rounding onesided reads no output statistics: drop --hout")
        hsrc = None
    else:
        hdir = Path(a.hout) if a.hout else work / "hout"
        _allow_hout_prune = bool(getattr(a, "low_disk", False)) and not bool(a.keep_work)
        _preexisting_work_hout = bool(a.hout is None and not resumed and (hdir / "manifest.json").exists())
        hout_internal = bool(
            _allow_hout_prune
            and (
                getattr(a, "hout_internal", False)
                or (a.hout is None and not _preexisting_work_hout)
            )
        )
        if hout_internal and role != RunRole.WORKER:
            log(
                "WARNING: --low-disk-noresume active: internal work/hout/layer*.pt files will be deleted after each layer "
                "commits to save disk space (pass --keep-work or --hout <dir> to preserve saved H_out)."
            )
        if (resumed and hout_internal and all_hout_assembled
                and state.get("phase") in (RunPhase.TABLES.value, RunPhase.WRITE.value, RunPhase.DONE.value)
                and state.get("hout") is not None and not (hdir / "manifest.json").exists()):
            hsrc = None
        else:
            if not a.hout and not (hdir / "manifest.json").exists():
                if a.worker:
                    raise SystemExit("--worker: the output statistics are not built yet (start workers after the lead "
                                     "has built them)")
                log(f"building output statistics in {hdir} (seed {a.hout_seed}, {calib_n} rows; child process)")
                (work / "hout_in").mkdir(exist_ok=True)
                atomic_torch_save(base.clone(), work / "hout_in" / "ids.pt")
                atomic_write_json(work / "hout_in" / "text.json", rows_text)
                hout_row_chunk = getattr(a, "hout_row_chunk", None) or getattr(a, "row_chunk", None)
                hout_segment = getattr(a, "hout_segment", None) or getattr(a, "segment", None)
                hout_argv = ["--model", a.model, "--ids", str(work / "hout_in" / "ids.pt"),
                       "--text-json", str(work / "hout_in" / "text.json"), "--out", str(hdir), "--work",
                       str(tdir / "hout_work"), "--seed", str(a.hout_seed),
                       "--threads", str(a.threads),
                       "--row-chunk", str(hout_row_chunk if hout_row_chunk is not None else "auto"),
                       "--segment", str(hout_segment if hout_segment is not None else "auto"),
                       "--experts", effective_hout_experts(a), "--sums", a.hout_sums,
                       "--device", dev, "--offload-experts", a.offload_experts,
                       "--expert-source", a.expert_source, "--kl-mask", _hout_kl_mode] + (
                       ["--text-dir", str(a.text)] if a.text else []) + (
                       ["--offload-expert-chunk", str(a.offload_expert_chunk)] if a.offload_expert_chunk is not None else []) + (
                       ["--model-settings", a.model_settings] if a.model_settings else []) + (
                       ["--width-map", str(a.width_map)] if (a.width_map and not multi_plan) else []) + (
                       ["--no-mtp"] if not need_mtp_hout else [])
                if a.budget_min is not None:
                    hout_argv += ["--budget-min", f"{a.budget_min - (time.time() - T0) / 60:.2f}"]
                with clock.phase("statistics"):
                    rc = _run_stage_subprocess(
                        "fitq.convert.hout_run",
                        hout_argv,
                        extra_env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
                    )
                if rc == 3:
                    log("budget reached while building the output statistics: rerun to resume")
                    sys.exit(3)
                if rc != 0:
                    raise SystemExit(f"output statistics failed (fitq.convert.hout_run exit {rc})")
                if not a.keep_work and (hdir / "manifest.json").is_file():
                    shutil.rmtree(tdir / "hout_work", ignore_errors=True)
                    shutil.rmtree(work / "hout_in", ignore_errors=True)
            exp_opt = effective_moe_experts(a) == "onesided" and a.hout_experts is None
            hsrc = HoutSource(hdir, legacy=False,
                              expect=hout_expect(
                                  model_id, rows_text, a.hout_seed,
                                  None, effective_hout_experts(a), a.hout_sums,
                                  kl_mask_sha256=_exp_km_sha,
                                  valid_mask_sha256=_exp_vm_sha,
                                  domain_weight_sha256=_exp_dw_sha,
                              ),
                              experts_optional=exp_opt)
            atexit.register(hsrc.close)
            _fh_no_mtp = hsrc.fisher_hout_no_mtp()
            if role not in (RunRole.LEAD_RECORD, RunRole.WORKER):
                prior_read = (state.get("hout") or {}).get("files_read")
                hsrc.verify_available(
                    todo,
                    assembled_layers=assembled_layers,
                    prior_files_read=prior_read,
                    allow_pruned_assembled=bool(hout_internal),
                    need_mtp=need_mtp_hout and not _fh_no_mtp,
                    mtp_assembled=mtp_assembled,
                )

    def hout_state():
        if hsrc is None:
            return dict(state["hout"]) if state.get("hout") else None
        hd = hsrc.describe()
        if state.get("hout"):
            hd["files_read"] = {**state["hout"].get("files_read", {}), **hd["files_read"]}
        return hd

    _hout_reclaimed = [0]

    def _prune_internal_hout(filename: str, layer_key: str, layer_file: Path, *, last_of_layer: bool = True) -> int:
        if hsrc is not None and hasattr(hsrc, "clear_cache"):
            hsrc.clear_cache()
        freed = prune_internal_hout_file(
            filename=filename, layer_key=layer_key, layer_file=layer_file, state=state, work=work,
            folder=folder, model_dir=Path(a.model), hout_dir=hdir, hout_internal=hout_internal,
            hout_legacy=False, keep_work=bool(a.keep_work), partial=bool(partial), record_to=a.record_to,
            is_worker=(role == RunRole.WORKER), last_of_layer=last_of_layer,
        )
        if freed > 0:
            _hout_reclaimed[0] += int(freed)
            log(f"  hout disk guard: pruned {filename} ({freed / 1e6:.1f} MB freed; total {_hout_reclaimed[0] / 1e9:.2f} GB)")
        return int(freed)

    # ---- the layer loop
    from fitq.format.container import Names as _HxNames, save_prepacked_source as _save_prepacked_source
    file_names_hdr = _HxNames.of(st.record_names())
    S = ids.shape[1]
    last_app = len(sched) - 1 if looped else max(todo)
    need_trunk = state["next"] <= last_app
    need_mtp_stream = bool(ends_too and arch.has_mtp and mtp_choice is not None
                           and not (work / "layers" / "MTP.pt").exists())
    need_head_stream = bool(ends_too and head_choice not in ("int8row", "exact") and not _head_is_done())
    need_streams = (need_trunk or need_mtp_stream or need_head_stream) and (not a.worker or a.capture_shards > 1)
    _elem_b = torch.empty((), dtype=arch.dtype).element_size()
    _sw = (lambda s: int(arch.sidecar_stream_width(s))) if sidecar_mode else (lambda _s: int(arch.W))
    est_stream_bytes = (
        int(base.shape[0]) * int(base.shape[1]) * _sw(int(base.shape[1])) * _elem_b * (2 if up_on else 1)
        + (int(long_ids.shape[0]) * int(long_ids.shape[1]) * _sw(int(long_ids.shape[1])) * _elem_b if long_ids is not None else 0)
        + (int(pool.shape[0]) * int(pool.shape[1]) * _sw(int(pool.shape[1])) * _elem_b if pool.shape[0] else 0)
    )
    auto_shm_dir, sidecar_store = None, None
    if need_streams:
        _shx_shm_reserve = int(_shx_shm_slots * _est_shared_ex_b) if shared_experts_shm_dir is not None else 0
        roots, auto_shm_dir = resolve_cgroup_aware_stream_roots(
            stream_dirs=a.stream_dirs, tdir=tdir, work=work, sig=sig, est_stream_bytes=est_stream_bytes,
            keep_work=bool(a.keep_work), is_worker=bool(a.worker), resumed=bool(resumed and state["next"] > 0),
            low_disk=bool(getattr(a, "low_disk", False)), dev=dev, shm_reserved_bytes=_shx_shm_reserve, log=log,
        )
        # Preserve the original full-row layout for auto-placed shared memory on legacy history-slots-v1.
        if auto_shm_dir is not None and state.get("carry_storage") == carry.VERSION:
            if state["next"] > 0:
                raise SystemExit("compact disk stream cannot resume from shared memory")
            del state["carry_storage"]
            if not a.worker:
                save_state()
        check_placement(tdir, roots)
        streams, sidecar_store = open_carry_streams(
            roots=roots, tdir=tdir, arch=arch, state=state, sig=sig, base=capture_ids, base_vm=capture_vm,
            long_ids=long_ids, long_vm=long_vm, pool=pool, pool_vm=pool_vm, up_on=up_on,
            is_worker=bool(a.worker), sidecar_mode=sidecar_mode, stream_cls=Stream)
        _streams_resume_ok = [state["next"] == 0]
        if auto_shm_dir is not None and not a.worker:
            from fitq.convert.runtime.ux import register_shm_cleanup_path
            _shm_cleaned = [False]

            def _teardown_auto_shm(*, allow_budget_keep: bool, _d=auto_shm_dir) -> None:
                if _shm_cleaned[0]:
                    return
                if allow_budget_keep and a.budget_min is not None and state.get("phase") not in WORKER_EXIT_PHASES:
                    return
                _shm_cleaned[0] = True
                teardown_auto_shm_streams(
                    _d, streams, tdir, state_path=state_p, exit_phases=WORKER_EXIT_PHASES,
                    persist=(not a.record_to and _streams_resume_ok[0]),
                )

            atexit.register(lambda: _teardown_auto_shm(allow_budget_keep=True))
            register_shm_cleanup_path(auto_shm_dir, cleanup_cb=lambda: _teardown_auto_shm(allow_budget_keep=False))
        if state["next"] > 0 and not a.worker:
            verify_active_streams_for_resume(
                streams, state, need_trunk=need_trunk, ends_too=ends_too,
                need_mtp_stream=need_mtp_stream, need_head_stream=need_head_stream, last_app=last_app,
                sidecar_store=sidecar_store,
            )
            _streams_resume_ok[0] = True
            if sidecar_store is not None:
                sidecar_store.reclaim_dead_sidecars(state["next"], state, keep_work=bool(a.keep_work))
    else:
        roots = stream_roots(a.stream_dirs, tdir)
        streams = {}
    if role != RunRole.WORKER:
        out_probe = folder
        while not out_probe.exists() and out_probe != out_probe.parent:
            out_probe = out_probe.parent
        try:
            out_dev = os.stat(out_probe).st_dev
            stream_scratch_b = sum(
                unallocated(s.path(p), s.nbytes)
                for s in streams.values()
                for p in (0, 1)
                if s.path(p).parent.exists() and os.stat(s.path(p).parent).st_dev == out_dev
            )
        except OSError:
            stream_scratch_b = 0
        pf_warn = preflight_disk_advisory(
            work=work,
            folder=folder,
            planned_bytes=estimate_planned_fitq_bytes(arch, st, choice, prot=prot),
            low_disk=bool(getattr(a, "low_disk", False)),
            keep_work=bool(a.keep_work),
            partial=bool(partial),
            record_to=a.record_to,
            scratch_bytes=stream_scratch_b,
        )
        if pf_warn:
            for _wl in pf_warn.splitlines():
                log(_wl)
    floors = [parse_floor(s) for s in a.disk_floor]
    mk = effective_moe_keep(a)
    # Only an explicit per-role :EFFORT pin on `experts=` bypasses --moe-keep; run-level --effort (e.g. 2x under
    # --quality max) stays decoupled from --moe-keep so unmapped / fixed-bits MoE runs keep the routed-expert cap
    # unless explicitly disabled with --moe-keep 0.
    explicit_role_exp_effort = any(
        s.startswith("experts=") and ":" in s.partition("=")[2] for s in (a.role_code or ())
    )
    ctx = LayerCtx(choice=choice, rots=rots, device=dev, damp=a.damp, damp_out=a.damp_out, lazy=a.lazy,
                   onesided=tuple(x for x in a.onesided.split(",") if x) + arch.no_grad_linears,
                   twosided=a.rounding == "twosided",
                   dense_twosided=(not arch.moe) or a.moe_dense == "twosided",
                   moe_eps=a.moe_eps,
                   cover_N=a.moe_cover_n, expert_chunk=a.expert_chunk,
                   keep_orig=bool(a.fingerprint),
                   role_choice=role_choice, width_choice=width_choice, protect=prot,
                   expert_stats=a.expert_stats, experts_twosided=effective_moe_experts(a) == "twosided",
                   up_lambda=a.upstream_lambda, up_rho=a.upstream_rho,
                   moe_keep=(0 if explicit_role_exp_effort else mk),
                   fp32_scales=True, settings=st, ad_cap=int(getattr(a, "ad_cap", 0) or 0),
                   full_stats=bool(getattr(a, "full_stats", False)), work=work,
                   clean_dead=getattr(a, "clean_dead", "none"))
    layer_diag_on = False
    if not (up_on or layer_diag_on):
        ctx.expert_names = file_names_hdr
        ctx.map_expert_parts = bool(reuse_chunks)
    _mo.bind_primary_ctx(multi_plan, ctx)
    cds = clean_dead_shares.Converter(ctx, a, log)   # --clean-dead empirical; several outputs: one measurement for all
    _load_layer_recs = lambda j: torch.load(work / "layers" / f"L{j:03d}.pt", weights_only=False)["records"]   # noqa: E731

    # ---- --upstream-lambda / --upstream-rho (study option): the compressed model's stream of the base rows
    emb_q = {}

    def comp_input(l: int, par: int, rows: slice) -> torch.Tensor:
        """the compressed model's input of layer l for these base rows; layer 0: arch.embed (with the model's own
        expansion, e.g. qwen4x's hyper-connection streams) over the stored embedding's values (--embedding: int8 rows by
        default)."""
        sc = streams["comp"]
        if l > 0:
            return sc.h[par][rows].to(dev)
        if a.embedding_choice == "int8row":
            return _embed_int8row_batch(arch, st.embedding_name, sc.ids[rows]).to(dev)
        if "w" not in emb_q:   # once: the whole table as stored (per row, so equal to the file's rows)
            from fitq.format.tables import rows_values
            if a.embedding_choice == "exact":
                R = arch.embed_w
            else:
                R = rows_values(embedding_record())
            emb_q["w"] = R.to(arch.embed_w.device, arch.embed_w.dtype)
        w0, arch.embed_w = arch.embed_w, emb_q["w"]
        try:
            return arch.embed(sc.ids[rows]).to(dev)
        finally:
            arch.embed_w = w0

    def upstream_report(l: int, up: dict, hres: dict) -> dict:
        d = sorted(float(torch.diagonal(v["N"]).sum() / torch.diagonal(hres["H"][k]).sum().clamp_min(1e-30))
                   for k, v in up.items())
        log(f"  layer {l}: upstream error tr(N)/tr(H) over {len(d)} inputs: min {d[0]:.4g} median "
            f"{d[len(d) // 2]:.4g} max {d[-1]:.4g}")
        return up

    @torch.no_grad()
    def _apply_layer_dense_records(l: int, layer) -> None:
        from fitq.convert.quality import apply_records
        p = work / "layers" / f"L{l:03d}.parts" / "dense.pt"
        recs = (torch.load(p, weights_only=False)["records"] if p.exists() else _load_layer_recs(l))
        pfx = arch.layer_prefix(l)
        apply_records(arch, layer, l, [r for r in recs if not getattr(r, "name", "").startswith(
            f"{pfx}{st.experts_module}.")], dev)

    @torch.no_grad()
    def comp_advance_rows(l: int, layer, par: int, rows_span: tuple[int, int]) -> None:
        """Advance compressed stream rows `[r0, r1)` through `layer` (already holding decoded weights if `l in todo`)."""
        r0, r1 = rows_span
        if r0 >= r1:
            return
        sc = streams["comp"]
        src = stream_reader(
            sc, par, a.calib_bs, dev, rows=(r0, r1),
            reclaim_consumed=bool(getattr(a, "low_disk", False) and not a.keep_work and not a.record_to),
        ) if l > 0 else None
        with (stream_writer(sc, 1 - par, a.calib_bs, dev, rows=(r0, r1)) as out,
              (src or contextlib.nullcontext()), arch.ple_cache([l], sc.ids[r0:r1])):
            it = iter(src) if src is not None else None
            seq_c = int(sc.ids.shape[1])
            for i in range(r0, r1, a.calib_bs):
                rows = slice(i, min(r1, i + a.calib_bs))
                vm_c = sc.valid_mask[rows] if getattr(sc, "valid_mask", None) is not None else None
                s_eff_c = compute_trimmed_seq_len(vm_c, seq_c)
                x = next(it)[2] if it is not None else comp_input(l, par, rows)
                if s_eff_c < seq_c:
                    y_c = arch.run_layer(layer, l, x[:, :s_eff_c].contiguous(), sc.ids[rows][:, :s_eff_c].contiguous())
                    out.put(i, pad_trimmed_output(y_c, seq_c))
                else:
                    out.put(i, arch.run_layer(layer, l, x, sc.ids[rows]))

    @torch.no_grad()
    def comp_advance(l: int, layer, par: int) -> None:
        if l in todo:
            _apply_layer_dense_records(l, layer)
        if shards:
            cap_coord.sharded_comp_advance(l, layer, par)
        else:
            comp_advance_rows(l, layer, par, (0, streams["comp"].N))
        if l == 0:
            emb_q.clear()

    (work / "layers").mkdir(exist_ok=True)
    (work / "fp").mkdir(exist_ok=True)
    t_layer = []
    last = max(todo)

    def worker_active():
        if registered:
            worker_beat(work, T0)

    class ChunkStore(_BaseChunkStore):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, work=work, budget_min=a.budget_min, t0=T0, log=log, on_active=worker_active,
                             expert_names=ctx.expert_names, **kwargs)

    class SharedChunkStore(_BaseSharedChunkStore):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, work=work, budget_min=a.budget_min, t0=T0, log=log, on_active=worker_active,
                             expert_names=ctx.expert_names, **kwargs)

    def embedding_record():
        from fitq.format.records import ExactTensor
        from fitq.format.tables import int8_rows, packed_rows
        c, name = a.embedding_choice, st.embedding_name
        if c == "exact":
            return ExactTensor(name=name, tensor=arch.ck.get(name), role="embedding")
        if c == "int8row":
            return int8_rows(name, arch.ck.get(name))[0]
        store = ChunkStore("EMBED")
        got = store.load("rows")
        if got is None:
            store.before()
            got, _ = packed_rows(name, arch.ck.get(name), role="embedding", device=dev, choice=c)
            store.save("rows", got)
        return got

    def enc_total(name: str) -> dict: return _enc_total_impl(work, name, log=log)
    def _dense_shard_n_gpus() -> int:
        return 1 if not a.expert_workers else max(2, int(a.capture_shards or 1), len(live_workers(work, max(1.0, a.lead_claim_idle_min))) + 1)
    def _post_dense_shards(layer, l: int, pfx: str, hres: dict, hd, c, store, *, only: set | None = None, stage: int = 0):
        return _post_dense_shards_impl(layer, l, pfx, hres, hd, c, store, capd=capd, sig=sig, log=log, only=only, stage=stage, hsrc=hsrc, n_gpus=_dense_shard_n_gpus())
    def _dense_stage_sharded(layer, l: int, pfx: str, hres: dict, hd, c, store, *, only: set | None = None, stage: int = 0):
        return _dense_stage_sharded_impl(layer, l, pfx, hres, hd, c, store, capd=capd, sig=sig, log=log, only=only, stage=stage, hsrc=hsrc, n_gpus=_dense_shard_n_gpus())
    def dense_part(layer, l: int, hres: dict, hd, c, *, store=None) -> dict:
        return dict(zip(("records", "stats", "orig"), _dense_stage_sharded(layer, l, arch.layer_prefix(l), hres, hd or None, c, store, stage=0)))
    def dense_part_multi(layer, l: int, hres: dict, hd, ctxs: list, store, *, stats_acc: dict[str, int] | None = None):
        return _dense_stage_sharded_multi_impl(layer, l, arch.layer_prefix(l), hres, hd or None, ctxs, store, capd=capd, sig=sig, log=log, hsrc=hsrc, n_gpus=_dense_shard_n_gpus(), stats_acc=stats_acc)

    _committer = AsyncLayerCommitter(enabled=(not up_on and not a.worker)); atexit.register(_committer.close)
    _part_saver = AsyncPartSaver(enabled=(not a.worker), thread_prefix="fitq-partsave"); atexit.register(_part_saver.close)

    def _write_commit(name: str, records: list, stats: dict, orig, orig_experts, use_prepacked: bool) -> None:
        write_and_cleanup_layer_commit(
            name=name, work=work, capd=capd, records=records, stats=stats, orig=orig, orig_experts=orig_experts,
            use_prepacked=use_prepacked, file_names_hdr=file_names_hdr, save_prepacked_fn=_save_prepacked_source,
            atomic_torch_save_fn=atomic_torch_save, atomic_write_json_fn=atomic_write_json, enc_total_fn=enc_total,
            drop_spill_fn=drop_spill, round_from=a.round_from, save_orig=False, fingerprint=bool(a.fingerprint),
            arch_dtype=arch.dtype, low_disk_sig=sig if reuse_chunks else None, shared_expert_store=shared_expert_store)

    def _commit_layer(name: str, records: list, stats: dict, orig, orig_experts, *, use_prepacked: bool = True,
                      layer_key: str | None = None, async_ok: bool = False, on_committed=None) -> int:
        nw = sum(math.prod(r.shape) for r in records if isinstance(r, stored))
        est_bytes = sum(stored_record_bytes(r) for r in records if isinstance(r, stored))
        def _do_write() -> int:
            _write_commit(name, records, stats, orig, orig_experts, use_prepacked)
            return nw
        def _on_done(nw_done: int) -> None:
            state["stats"].update(stats)
            state.setdefault("layers", {})[layer_key or name] = LayerStatus.ASSEMBLED.value
        _committer.submit(_do_write, _on_done, on_async_complete=on_committed, est_bytes=int(est_bytes), sync=not (async_ok and use_prepacked))
        return nw

    def _commit_moe_saved(l: int, parts: Path, E: int, I: int, I2: int, D: int, gu_sign_rec, *,
                          dense_man: dict | None = None, use_prepacked: bool, async_ok: bool) -> None:
        commit_moe_layer_parts(
            l=l, parts=parts, dense_man=dense_man, E=E, I=I, I2=I2, D=D, gu_sign_rec=gu_sign_rec,
            tap_chunk=a.tap_chunk, expert_chunk=a.expert_chunk, ctx=ctx, layer_prefix=arch.layer_prefix(l),
            experts_module=st.experts_module, stored_types=stored, use_prepacked=use_prepacked, async_ok=async_ok,
            committer=_committer, write_commit_fn=_write_commit, state=state, work=work, hsrc=hsrc,
            hout_internal=bool(hout_internal), hout_state_fn=hout_state, save_state_fn=save_state,
            prune_internal_hout_fn=_prune_internal_hout, clock=clock, layers_done_fn=layers_done, log=log)

    def quantise_layer(l, layer, hres, calls, defer: bool = False, ex=None, *,
                       prior_etap=None, prior_etap_apps: list[int] | None = None,
                       async_commit: bool = False, on_committed=None):
        """Rounds and saves layer l; returns the number of packed / plain weights it stored (0 when done in an earlier job),
        or None when defer and expert chunks are still with card workers (finish_layer assembles it later). layer None:
        the dense part and every expert part are saved already (ex: an object with the experts' shape only)."""
        if multi_plan is not None:
            m_store = (SharedChunkStore(f"L{l:03d}", lead=True, defer=False, part_saver=_part_saver)
                       if a.expert_workers else None)
            return _mo.quantise_layer_multi(
                l=l, layer=layer, hres=hres, calls=calls, ex=ex, plan=multi_plan, primary_ctx=ctx, arch=arch, st=st, a=a, work=work, capd=capd,
                state=state, sig=sig, hsrc=hsrc, hout_internal=bool(hout_internal), file_names_hdr=file_names_hdr, up_on=up_on,
                commit_primary_fn=_commit_layer, log=log, prior_etap=prior_etap, prior_etap_apps=prior_etap_apps,
                store=m_store, hall_path=((capd / f"L{l:03d}.hall.pt") if a.expert_workers else None),
                n_workers_hint=(_dense_shard_n_gpus() if a.expert_workers else 1),
                dense_sharded_fn=(dense_part_multi if a.expert_workers else None), cds=cds)
        if (work / "layers" / f"L{l:03d}.pt").exists():
            if shared_expert_store is not None:
                shared_expert_store.unlink_layer(f"L{l:03d}")
            if not a.round_from:   # a recording is only read
                drop_spill(capd, f"L{l:03d}")   # --capture-spill (this or an earlier job): shards not needed
                cleanup_dense_shards(capd / f"L{l:03d}.dshards")
            if hsrc is not None:
                hsrc.note(l, prior_files_read=(state.get("hout") or {}).get("files_read"),
                          allow_pruned=bool(hout_internal))
            state.setdefault("layers", {})[str(l)] = LayerStatus.ASSEMBLED.value
            return 0   # done in an earlier job (in-memory chunk resumed mid-chunk)
        ex = arch.experts(layer) if layer is not None else ex
        dense_only_l = (ex is None or a.dense_only)
        lazy_h = bool(a.expert_workers and dense_only_l and hsrc is not None and not hsrc.legacy)
        hl = ({"dense": hsrc.layer_dense_keys(l), "experts": None} if lazy_h
              else (hsrc.layer(l) if hsrc is not None else {"dense": None, "experts": None}))
        pfx = arch.layer_prefix(l)
        store = (SharedChunkStore(f"L{l:03d}", lead=True, defer=bool(defer and ex is not None), part_saver=_part_saver)
                 if a.expert_workers else ChunkStore(f"L{l:03d}", part_saver=_part_saver))
        try:
            got = store.load("dense")
            if got is None:
                if a.expert_workers:
                    got = dense_part(layer, l, hres, hl["dense"], ctx, store=store)
                    if not dense_only_l:
                        store.before()
                        store.save("dense", got)
                else:
                    store.before()
                    got = dense_part(layer, l, hres, hl["dense"], ctx)
                    if dense_only_l:
                        store.record_enc("dense")   # pure dense: skip throwaway dense.pt double-write
                    else:
                        store.save("dense", got)
            shared_dn_hout = (
                shared_down_hout_from_dense(hl["dense"], int(ex.gate_up_proj.shape[2]), st, l)
                if (ex is not None and not a.dense_only and isinstance(hl["dense"], dict))
                else None
            )
            hl["dense"] = None
            records, stats, orig = got["records"], got["stats"], got["orig"]
            ctx.signs_done.update(r.key for r in records if isinstance(r, SignVector))   # loaded part: no second record
            o2 = None
            if ex is not None and not a.dense_only:   # --dense-only: the routed experts stay original (no records)
                if layer is not None and hasattr(arch, "maybe_offload_experts_for_rounding"):
                    arch.maybe_offload_experts_for_rounding(layer, l, where=f"layer {l}")
                k_gu = f"L{l}.in.{st.experts_module}.gate_up"
                had = k_gu in ctx.signs_done
                try:
                    r2, s2, o2 = cds.measured(round_experts)(
                        ex, l, pfx, f"L{l}", "", calls, hl["experts"], ctx, log,
                        tap_chunk=a.tap_chunk, chunks=store, shared_down_hout=shared_dn_hout, prior_etap=prior_etap,
                        prior_etap_sig=(sig if prior_etap is not None else None), prior_etap_apps=prior_etap_apps,
                        hall_path=((capd / f"L{l:03d}.hall.pt") if a.expert_workers else None),
                        n_workers_hint=(_dense_shard_n_gpus() if a.expert_workers else 1))
                except Pending:
                    if not had:
                        ctx.signs_done.discard(k_gu)   # its sign record goes with the layer when it is assembled
                    return None
                finally:
                    del shared_dn_hout
                records += r2
                stats.update(s2)
        finally:
            store.flush()
        return _commit_layer(
            f"L{l:03d}", records, stats, orig, o2,
            use_prepacked=not (up_on or layer_diag_on),
            layer_key=str(l),
            async_ok=async_commit,
            on_committed=on_committed,
        )

    def finish_layer(l: int, block: bool) -> None:
        """A layer whose parts were left to card workers (deferred): assembled when every part exists (block:
        waits, takes over chunks of stopped workers, rounds them itself)."""
        if _layer_done(l):
            pending.remove(l)
            return
        if multi_plan is not None:
            _mo.finish_layer_multi(l, block=block, capd=capd, arch=arch, clock=clock, quantise_layer_fn=quantise_layer,
                                   load_dense_task_fn=load_dense_task, load_calls_fn=load_calls, pending=pending, layers_done_fn=layers_done)
            return
        parts = work / "layers" / f"L{l:03d}.parts"
        if block:
            worker_coord.flush_parts()
        else:
            worker_coord.flush_parts_for(parts)
        dcap = capd / f"L{l:03d}.dshards"
        mp = dcap / "manifest_00.json"
        is_pure_dense_l = (not arch.moe) or (
            not (capd / f"L{l:03d}.calls.pt").is_file()
            and (mp.is_file() or (capd / f"L{l:03d}.dense.pt").is_file())
        )
        if is_pure_dense_l:
            finish_pure_dense_layer(
                l=l, block=block, arch=arch, ctx=ctx, work=work, capd=capd, parts=parts, dcap=dcap, mp=mp,
                worker_coord=worker_coord, shared_store_cls=SharedChunkStore,
                drain_dense_shards_fn=_drain_dense_shards_block, commit_layer_fn=_commit_layer,
                pending=pending, clock=clock, layers_done_fn=layers_done, dev=dev, log=log, hsrc=hsrc,
                hout_internal=bool(hout_internal), state=state, hout_state_fn=hout_state,
                save_state_fn=save_state, prune_internal_hout_fn=_prune_internal_hout,
                use_prepacked=not (up_on or layer_diag_on),
            )
            return
        E = st.value(arch.tc, "num_experts")
        tp_f = plan_expert_tap_chunks(E, a.tap_chunk, a.expert_chunk, ctx, arch.layer_prefix(l), st.experts_module)
        keys = [k for _, _, ks in tp_f for k in ks]
        dense_ok, dense_man = moe_dense_parts_ready(work, capd, l)
        if dense_ok and all((parts / f"{k}.pt").exists() for k in keys):
            I = st.value(arch.tc, "expert_width")
            D = st.value(arch.tc, "expert_hidden_size") or st.value(arch.tc, "hidden_size")
            I2 = I * (2 if st.caps.experts_gated else 1)
            k_gu = f"L{l}.in.{st.experts_module}.gate_up"
            U_gu = ctx.rots.get(k_gu, D)
            gu_sign_rec = SignVector(key=k_gu, neg=(U_gu.signs < 0).cpu(), block=U_gu.b) if U_gu.b > 1 else None
            _commit_moe_saved(
                l, parts, E, I, I2, D, gu_sign_rec, dense_man=dense_man,
                use_prepacked=not (up_on or layer_diag_on),
                async_ok=bool(not block and not a.record_to),
            )
            pending.remove(l)
            return
        elif block:
            cp = capd / f"L{l:03d}.calls.pt"
            hres = None
            if not (parts / "dense.pt").exists():
                if dense_man is not None:
                    d_recs, d_stats, d_orig, _ = _drain_dense_shards_block(
                        l=l, arch=arch, ctx=ctx, dcap=dcap, parts=parts, man=dense_man,
                        store=SharedChunkStore(f"L{l:03d}", lead=True, defer=False),
                        clock=clock, dev=dev, log=log, hsrc=hsrc,
                    )
                    st_dp = SharedChunkStore(f"L{l:03d}", lead=True, defer=False)
                    st_dp.before()
                    st_dp.save("dense", {"records": d_recs, "stats": d_stats, "orig": d_orig})
                else:   # --pipeline / --round-from: dense task
                    hres = load_dense_task(capd / f"L{l:03d}.dense.pt")
                    if hres is None:
                        raise SystemExit(f"layer {l}: no dense part and no dense task ({capd}/L{l:03d}.dense.pt): "
                                         f"its input statistics are lost and cannot be recaptured from this work "
                                         f"directory (the layer's input stream is overwritten); convert again in a new "
                                         f"work directory")
            with arch.offload_phase_scope("full"):
                layer = arch.build_layer(l)
            ex_l = arch.experts(layer)
            dead.layer(f"layer {l}", ex_l)
            calls_l = load_calls(cp) if ex_l is not None else None
            etap_p, etap_apps = None, None
            ep_meta = capd / f"L{l:03d}.etap.json"
            if ep_meta.is_file():
                em = json.loads(ep_meta.read_text())
                if em.get("sig") != sig:
                    raise RuntimeError(f"{ep_meta}: signature mismatch")
                etap_p, etap_apps = Path(em["etap_dir"]), list(em["apps"])
            with clock.phase("rounding"):
                nw = quantise_layer(l, layer, hres, calls_l, prior_etap=etap_p, prior_etap_apps=etap_apps)
            del layer
            gc.collect()   # see the layer loop: patched forwards keep a layer's modules in reference cycles
        else:
            return
        pending.remove(l)
        clock.progress(layers_done(), nw)
        task = parts / "dense.task.json"   # --pipeline: who rounded the dense task (work_layer)
        log(f"layer {l}: expert parts assembled" + (", dense task {sec:.0f}s by {by} {host}:{pid}".format(
            **json.loads(task.read_text())) if task.exists() else ""))

    def layers_done():
        return sum(_layer_done(j) for j in todo)

    def loop_kw(l: int) -> dict:
        return dict(work=work, capd=capd, sched=sched, tap_chunk=a.tap_chunk, expert_chunk=a.expert_chunk, ctx=ctx,
                    layer_prefix=arch.layer_prefix(l), experts_module=st.experts_module, dev=dev, sig=sig, log=log)

    def loop_save(l: int, ai: int, hres: dict, calls, ex=None) -> None:
        save_loop_application(l, ai, hres, calls, ex, dense_only=bool(a.dense_only), atomic_torch_save_fn=atomic_torch_save,
                              drop_spill_fn=drop_spill, **loop_kw(l))

    def loop_merge(l: int, ai: int, hres: dict, calls, ex):
        return merge_loop_applications(l, ai, hres, calls, ex, **loop_kw(l))

    # layers the lead captured (reached their last application) and left to card workers in an earlier job
    last_app_of = {l: max(j for j, (m, _) in enumerate(sched) if m == l) for l in todo}
    pending = [l for l in todo if a.expert_workers and last_app_of[l] < state["next"]
               and not (work / "layers" / f"L{l:03d}.pt").exists()]
    if role != RunRole.WORKER:
        for l in (l for l in todo if looped and last_app_of[l] < state["next"]):   # killed before its loop files went
            drop_loop_state(work, l, capd)
        # a layer (or MTP) assembled after the last state save (kill / budget exit in between): restore its stats
        mtp_pfx = st.drafting["prefix"] if (arch.has_mtp and st.drafting) else None
        got = restore_layer_stats(state, work / "layers", todo, st.prefix + "layers.", mtp_prefix=mtp_pfx)
        if got:
            log(f"layers {got}: stats restored from their layer files (assembled after the last state save)")
            save_state()
        _mo.restore_secondary_layer_stats(state, multi_plan, todo, st.prefix + "layers.")
    if role == RunRole.LEAD_ROUND_FROM:   # nothing to forward: every --layers layer is open, rounded from the recording
        missing = [l for l in todo if f"L{l:03d}" not in man["layers"]]
        if missing:
            raise SystemExit(f"--round-from {capd}: layers {missing} are not in the recording "
                             f"(it holds {sorted(man['layers'])})")
        for l in todo:   # the coverage record of each layer, as its forward left it
            if man["layers"][f"L{l:03d}"].get("coverage") is not None:
                state["coverage"][str(l)] = man["layers"][f"L{l:03d}"]["coverage"]
        pending = [l for l in todo if not _layer_done(l)]
        state["next"] = last_app + 1
        state["phase"] = RunPhase.DRAIN_PENDING.value
        save_state()
        log(f"--round-from {capd}: layers {pending} open (recorded by converter {man['converter']})")

    def coverage_file(l: int, per_call: list, ai: int | None = None) -> None:
        per = torch.stack(per_call)
        (work / "coverage").mkdir(exist_ok=True)
        atomic_torch_save({"rows_per_call": a.calib_bs, "tokens_per_row": S, "counts": per,
                           **({"base_row_order": sig_inputs["base_row_order"]} if "base_row_order" in sig_inputs else {})},
                          work / "coverage" / (f"L{l:03d}.a{ai:03d}.pt" if ai is not None else f"L{l:03d}.pt"))
        n = per.sum(0)
        log(f"  layer {l}: base rows route {int(n.sum())} expert-tokens; per expert min {int(n.min())} "
            f"median {int(n.median())} max {int(n.max())}, {int((n == 0).sum())} experts without a token")

    deferred_to: set[int] = set()
    claim_asked: list[float] = []

    dense_cross_pipe = bool(
        a.expert_workers and not arch.moe and multi_plan is None
        and not up_on and not looped and not a.record_to
        and len(todo) >= _dense_shard_n_gpus()
    )
    _est_raw_fn = (lambda: max((estimate_layer_raw_bytes(arch, li) for li in todo), default=0)) if a.offload_experts == "never" else (lambda: estimate_layer_raw_bytes(arch, min(todo)) if todo else 0)
    _est_layer_raw_b = max(_est_raw_fn(), int(_est_shared_ex_b))
    _est_moe_calls_b = estimate_moe_layer_calls_bytes(streams, arch, st) if arch.moe else 0
    _shx_shm_per_layer = int(_est_shared_ex_b) if shared_experts_shm_dir is not None else 0
    moe_pipe_plan = resolve_moe_window_plan(
        is_moe=bool(arch.moe), expert_workers=bool(a.expert_workers), mode="streamed", up_on=up_on,
        layer_diag_on=False, looped=looped, record_to=a.record_to, dense_only=bool(a.dense_only),
        n_todo=len(todo), explicit_pipeline=int(a.pipeline), est_calls_bytes=_est_moe_calls_b,
        est_layer_raw_bytes=_est_layer_raw_b, capd=capd, capture_spill=bool(a.capture_spill), device=dev,
        n_gpus=_dense_shard_n_gpus(), auto_shm_active=(auto_shm_dir is not None),
        shared_expert_shm_bytes=_shx_shm_per_layer,
    )
    _moe_clamp_log = MoePipeClampLogger()
    moe_cross_pipe = bool(moe_pipe_plan.enabled and not a.worker and multi_plan is None)
    cross_pipe = bool(a.pipeline or dense_cross_pipe or moe_cross_pipe)
    if arch.moe and a.expert_workers and not a.worker:
        log(f"moe cross-layer pipeline: {'on' if moe_cross_pipe else 'off'} "
            f"(window={moe_pipe_plan.window}, extra_inflight={moe_pipe_plan.extra_inflight}, reason={moe_pipe_plan.reason})")

    def lead_gate() -> bool:
        if (dense_cross_pipe or moe_cross_pipe) and not a.pipeline:
            return True
        now = time.time()
        if not claim_asked:
            claim_asked.append(now)
        return lead_may_claim(work, a.lead_claim_idle_min, T0, a.lead_claim_grace_min, since=claim_asked[0])

    _moe_e_pool = int(st.value(arch.tc, "num_experts") or 0) if arch.moe else 0
    _moe_d_pool = int(st.value(arch.tc, "expert_hidden_size") or arch.D) if arch.moe else 0
    _pool_stop_est = resolve_moe_cover_stop_at(a.moe_cover_n, a.coverage, _moe_d_pool) if (arch.moe and "pool" in streams) else None
    _verified_rc = (
        discover_verified_route_counts(
            hsrc=hsrc, width_map_path=a.width_map, ids_sha256=text.get("ids_sha256"),
            base_ids_sha256=rows_text["base_ids_sha256"], calib_n=calib_n, num_experts=_moe_e_pool,
        )
        if (arch.moe and "pool" in streams and not looped and not need_mtp_stream and not a.record_to)
        else None
    )
    last_pool_layer = compute_last_pool_layer(
        todo, stop_at=_pool_stop_est, num_experts=_moe_e_pool, base_route_counts=_verified_rc,
        need_mtp_stream=need_mtp_stream, looped=looped, record_to=a.record_to,
    )
    if (last_pool_layer is not None and todo and last_pool_layer < max(todo)
            and arch.moe and "pool" in streams and not a.worker):
        log(f"pool pruning: verified base routing counts cover tail layers > {last_pool_layer} (skipping pool pass)")

    cap_coord = CaptureShardCoordinator(
        a=a, arch=arch, dev=dev, work=work, tdir=tdir, capd=capd, sig=sig, todo=todo,
        streams=streams, emb_q=emb_q, up_on=up_on, t0=T0, log=log, worker_active=worker_active,
        comp_input=comp_input, comp_advance_rows=comp_advance_rows,
        apply_layer_dense_records=_apply_layer_dense_records, upstream_report=upstream_report,
        resolve_cover_stop_at=resolve_moe_cover_stop_at, need_mtp_stream=need_mtp_stream,
        last_pool_layer=last_pool_layer, sidecar_store=sidecar_store,
    )
    shards = cap_coord.enabled
    shard_root = cap_coord.shard_root
    if shards and not a.worker:
        atexit.register(cap_coord.cleanup_active_accums)

    worker_coord = WorkerCoordinator(
        a=a, arch=arch, st=st, ctx=ctx, hsrc=hsrc, dev=dev, work=work, tdir=tdir, capd=capd,
        sig=sig, todo=todo, last_app=last_app, ends_too=ends_too, mtp_choice=mtp_choice,
        mtp_experts_choice=mtp_experts_choice, head_choice=head_choice, clock=clock, t0=T0, log=log,
        worker_active=worker_active, shared_store_cls=SharedChunkStore, dense_part_fn=dense_part,
        cap_coord=cap_coord, lead_gate_fn=lead_gate, multi_plan=multi_plan,
    )

    if a.worker:
        worker_coord.run_worker_loop(state_p)
        return
    atexit.register(worker_coord.close)

    _lead_idle_sec = [0.02]
    _moe_num_experts = int(st.value(arch.tc, "num_experts") or 0) if arch.moe else 0
    _cur_pw = [max(1, moe_pipe_plan.window)]

    def lead_work(j: int, *, extra_yield=None) -> bool:
        name = f"L{j:03d}"
        is_dshard = (capd / f"{name}.dshards" / "manifest_00.json").is_file()
        is_moe_l = (capd / f"{name}.calls.pt").is_file()
        ready = (
            is_dshard
            or (work / "layers" / f"{name}.parts" / "dense.pt").exists()
            or (capd / f"{name}.dense.pt").exists()
            or (work / "layers" / f"{name}.pt").exists()
        )
        if not ready:
            finish_layer(j, block=True)
            _lead_idle_sec[0] = 0.02
            return True
        if not lead_gate():
            if j not in deferred_to:
                deferred_to.add(j)
                n = len(live_workers(work, a.lead_claim_idle_min))
                log(f"lead: {name}'s open work left to {n} live card workers (active within "
                    f"{a.lead_claim_idle_min:g} min)" + ("" if n else
                    f"; grace: no worker registered since this start, {a.lead_claim_grace_min:g} min"))
            return False
        yield_fn = extra_yield
        if (arch.moe and _moe_num_experts > 0 and cross_pipe and pending
                and len(pending) >= max(2, _cur_pw[0]) and j > min(pending)):
            oldest = min(pending)
            _old_ready = lambda _old=oldest: moe_layer_ready_with_dshards(  # noqa: E731
                work, capd, _old, _moe_num_experts, a.tap_chunk, a.expert_chunk, ctx, arch.layer_prefix(_old), st.experts_module,
            )
            yield_fn = (lambda _a=_old_ready, _b=extra_yield: _a() or _b()) if extra_yield is not None else _old_ready
        did = False
        if is_dshard:
            did = worker_coord.work_dense_shards(who="lead", only_layer=j, gate=lead_gate, should_yield=yield_fn)
            if not did and is_moe_l:
                did = worker_coord.work_layer(name, who="lead", should_yield=yield_fn)
        else:
            did = worker_coord.work_layer(name, who="lead", should_yield=yield_fn)
        if did:
            _lead_idle_sec[0] = 0.02
        return did

    def lead_idle():
        if a.budget_min and (time.time() - T0) / 60 > a.budget_min:
            _committer.flush()
            log("budget: stopping while waiting for card workers (parts saved, rerun to resume)")
            sys.exit(3)
        worker_coord.poll_part_errors()
        _committer.poll_completed()
        time.sleep(_lead_idle_sec[0])
        _lead_idle_sec[0] = min(0.25, _lead_idle_sec[0] * 2.0)

    def lead_assemble(j: int):
        worker_coord.poll_part_errors()
        _committer.poll_completed()
        if arch.moe and cross_pipe and pending and j != min(pending):
            return   # deterministic 0, 1, 2, ... layer commit order on cross-layer MoE pipeline
        if _committer.has_inflight:
            return   # keep lead GPU busy while prior layer's async disk commit finishes
        finish_layer(j, block=False)
        if j not in pending:
            _lead_idle_sec[0] = 0.02
            if not _committer.has_inflight:
                state["hout"] = hout_state()
                save_state()
                _prune_internal_hout(f"layer{j:03d}.pt", str(j), work / "layers" / f"L{j:03d}.pt", last_of_layer=True)

    calls_max = [0]   # bytes of the largest layer's recorded calls so far (--disk-floor: the next capture's estimate)

    def floor_wait(l: int):
        """--disk-floor: before layer l's capture, wait until every floor holds with what the run still writes (stream
        files not yet allocated; on the calls' drive the largest layer's calls so far); open layers are assembled
        meanwhile (their calls are deleted then) and the budget still applies. Logged every 10 minutes."""
        t_log = 0.0
        while floors:
            left = [(s.path(p), unallocated(s.path(p), s.nbytes)) for s in streams.values() for p in (0, 1)]
            short = floor_shortfalls(floors, left + [(capd, calls_max[0] if l in todo else 0)])
            if not short:
                return
            if time.time() - t_log > 600:
                log(f"DISK FLOOR before layer {l}: {'; '.join(short)}: waiting")
                t_log = time.time()
            for j in list(pending):
                lead_assemble(j)
            lead_idle()
            time.sleep(25)

    _prefetcher = DriverLayerPrefetcher(arch, dev=dev, thread_prefix="fitq-prefetch")
    atexit.register(_prefetcher.close)
    _cap_merger = AsyncCaptureMerger(
        enabled=bool(
            moe_cross_pipe and shards and not up_on and not looped and not a.record_to
            and os.environ.get("FITQ_BG_CAPTURE_MERGE", "0").strip().lower() in ("1", "on", "true", "yes")
        )
    )
    atexit.register(_cap_merger.close)
    from fitq.convert.hout_hin_cache import maybe_open_dense_hin_cache
    _hin_reader = maybe_open_dense_hin_cache(
        hout_dir=(hdir if hsrc is not None else None), arch=arch, model_dir=a.model,
        base_ids=base, base_vm=base_vm, text=text, rec=rec, up_on=up_on, looped=looped,
        record_to=a.record_to, round_from=a.round_from, is_worker=bool(a.worker),
        has_long_stream=("long" in streams), ends_too=ends_too, need_mtp_stream=need_mtp_stream,
        head_choice=head_choice, log=log,
    )
    _elastic = ElasticScheduler(
        work, sig, enabled=bool(cross_pipe and shards and not up_on and not looped and not a.record_to),
        idle_min=max(1.0, a.lead_claim_idle_min), log_fn=log,
    )
    atexit.register(_elastic.cleanup)
    from fitq.convert.runtime.ux import RollingProgress, collect_resumable_shm_paths, reap_stale_fitq_shm, shm_signal_guard
    if role != RunRole.WORKER:
        if state["next"] <= last_app:
            set_phase(RunPhase.TRUNK)
        if shards and shard_root.exists():
            capshard.prune_stale_dirs(
                shard_root,
                keep_ord=(int(state["next"]) if state["next"] <= last_app else None),
                keep_parity=(int(state["parity"]) if state["next"] <= last_app else None),
                sig=sig,
                streams=(streams if streams else None),
                sidecar_store=sidecar_store,
            )
        _keep_shm = collect_resumable_shm_paths(work, tdir) | {p for p in (auto_shm_dir, shared_experts_shm_dir) if p is not None}
        reap_stale_fitq_shm(preserve=_keep_shm)
        atomic_write_json(work / "lead.ready", {"pid": os.getpid(), "sig": sig, "boot": state.get("lead_boot")})
    layer_prog = RollingProgress(max(1, last_app + 1), disk_path=folder, unit="layer")
    if (auto_shm_dir is not None or shared_experts_shm_dir is not None) and not a.worker:
        _shm_cm = shm_signal_guard(())
        _shm_cm.__enter__()
        atexit.register(_shm_cm.__exit__, None, None, None)
    _low_disk_reclaim = should_reclaim_input_inflight(
        streams, low_disk=bool(getattr(a, "low_disk", False)),
        keep_work=bool(a.keep_work), record_to=a.record_to, calib_bs=a.calib_bs, long_bs=long_bs,
    )

    def _reclaim_step_streams(dead_par: int, step_ai: int) -> None:
        pool_cutoff = last_pool_layer if (last_pool_layer is not None and not looped and not a.record_to) else last_app
        drop_pool = bool(step_ai >= pool_cutoff and not need_mtp_stream and not a.record_to)
        reclaim_dead_parity_streams(streams, dead_par, keep_work=bool(a.keep_work), drop_pool_both=drop_pool)
        if sidecar_store is not None:
            sidecar_store.reclaim_dead_sidecars(step_ai + 1, state, keep_work=bool(a.keep_work),
                                                drop_streams=({"pool"} if drop_pool else frozenset()))

    arch.offload_phase = "capture"
    while state["next"] <= last_app:
        ai, par = state["next"], state["parity"]
        l = sched[ai][0] if looped else ai
        app_kw = {"app": ai} if looped else {}   # run_layer's application (looped code paths only)
        last_of_l = not looped or ai == max(j for j, (m, _) in enumerate(sched) if m == l)
        if a.budget_min and t_layer and (time.time() - T0) / 60 + max(t_layer) / 60 > a.budget_min:
            _committer.flush()
            log(f"budget: stopping before layer {l} (state saved, rerun to resume)")
            sys.exit(3)
        t1 = time.time()
        if cross_pipe:   # K captured layers open: work on any open layer until one is assembled
            if arch.moe:
                _pw, _pw_why = effective_moe_window(
                    moe_pipe_plan, measured_calls_bytes=calls_max[0], est_layer_raw_bytes=_est_layer_raw_b,
                    capd=capd, auto_shm_active=(auto_shm_dir is not None),
                    shared_expert_shm_bytes=_shx_shm_per_layer,
                )
                if (_clamp_msg := _moe_clamp_log.update(l, _pw, moe_pipe_plan.window, _pw_why)):
                    log(_clamp_msg)
            else:
                _pw = a.pipeline if a.pipeline else max(2, len(live_workers(work, max(1.0, a.lead_claim_idle_min))) + 1)
            _cur_pw[0] = max(1, int(_pw))
            _elastic.refresh(window=_cur_pw[0], pending_count=len(pending), pending_layers=pending)
            if _shx_prepop is not None and pending and not (work / "layers" / f"L{l:03d}.pt").exists():
                _shx_prepop.submit(l)
            pipeline_wait(pending, _pw, lead_work, lead_assemble, lead_idle)
            worker_coord.evict_committed_layer()
            if a.budget_min and t_layer and (time.time() - T0) / 60 + max(t_layer) / 60 > a.budget_min:
                _committer.flush()
                log(f"budget: stopping before the capture of layer {l} (state saved, rerun to resume)")
                sys.exit(3)
        floor_wait(l)
        assembled_this_step: list[tuple[int, bool]] = []
        if True:
            tc = time.time()
            nxt_l = (
                (sched[ai + 1][0] if looped else (ai + 1))
                if (_prefetcher is not None and ai + 1 <= last_app)
                else None
            )
            worker_coord.prepare_for_layer(l)
            _hin_hit = bool(_hin_reader is not None and not _layer_done(l))
            _need_lead_layer = (not _hin_hit) or (l in todo and not (a.pipeline or dense_cross_pipe))
            layer = ((_prefetcher.build(l, nxt_l) if _prefetcher is not None else arch.build_layer(l))
                     if _need_lead_layer else None)
            if (hsrc is not None and not hsrc.legacy and nxt_l is not None and nxt_l != l
                    and nxt_l in todo and not (work / "layers" / f"L{nxt_l:03d}.pt").exists()):
                hsrc.prefetch(nxt_l, unpack_dense=(not a.expert_workers and not arch.moe))
            # Flush non-pipelined async commit BEFORE capture overwrites h[par]; cross_pipe keeps manifest + .parts on disk
            (_committer.poll_completed if cross_pipe else _committer.flush)()
            ex = arch.experts(layer) if layer is not None else None
            if _need_lead_layer:   # skip when lead did not build the layer (e.g. _hin_hit under pipeline)
                dead.layer(f"layer {l}", ex if l in todo else None)
            # a layer outside --layers is only forwarded (its output feeds the next layer): no input statistics and no
            # host copies of its experts' inputs, only their routing (the coverage record); the same hidden states
            # --capture-shards K > 1: the slices' processes make their own hooks and recorders (sharded_capture)
            hooks = HessianHooks(layer) if (l in todo and not shards and not _hin_hit) else None
            if a.record_to and l in todo and not shards:   # a re-recording (resumed job): the layer's earlier shards go
                drop_spill(capd, f"L{l:03d}")              # first (sharded: open_layer_plan)
            if ex is not None and not shards:
                ensure_superbatch_proxy(ex)
            recd = (ExpertRecorder(ex, inputs=l in todo, ad_cap=int(getattr(a, "ad_cap", 0) or 0), shares=cds.on and l in todo,
                                   spill=spill_dir(capd, f"L{l:03d}") if a.capture_spill and l in todo
                                   else None) if ex is not None and not shards else None)

            # the correction's 'x' pass is the base forward itself (UpstreamTap.first/second): per base batch the layer
            # runs on x (statistics, recorder, tap) and then on x~ (tap only), one forward of the original layer less
            # per batch.
            fuse_up = bool(up_on and hooks is not None and not _layer_done(l))
            utap = {}

            serial_receipts: dict[str, tuple[int, str]] = {}
            serial_trimmed: set[str] = set()
            serial_sidecar_receipts: dict[str, dict] = {}
            cap_coord.last_stream_receipts = None
            cap_coord.last_sidecar_receipts = None
            if _low_disk_reclaim and ai > 0:
                state["stream_input_reclaimed"] = {"step": ai, "parity": par}
                save_state()

            def run(st: Stream, bs: int, with_up: bool = False, stop_on_recd_done: bool = False):
                run_serial_capture_stream(
                    arch=arch, layer=layer, l=l, ai=ai, par=par, st=st, bs=bs, dev=dev, streams=streams,
                    hooks=hooks, recd=recd, utap=utap, comp_input=comp_input, app_kw=app_kw,
                    low_disk_reclaim=_low_disk_reclaim, with_up=with_up,
                    stop_on_recd_done=stop_on_recd_done, serial_receipts=serial_receipts,
                    trimmed_receipts=serial_trimmed, sidecar_store=sidecar_store,
                    sidecar_receipts=serial_sidecar_receipts,
                )

            _bg_published = False
            with clock.phase("capture"):
                if _hin_hit:
                    hres = (_hin_reader.load_layer(l, device=("cpu" if (a.pipeline or dense_cross_pipe) else dev))
                            if l in todo else None)
                elif shards:
                    _use_bg_merge = should_use_bg_capture_merge(
                        cap_merger_enabled=_cap_merger.enabled, ex=ex, in_todo=(l in todo), pending=pending,
                        layer_committed=(work / "layers" / f"L{l:03d}.pt").exists(), keep_orig=bool(ctx.keep_orig),
                    )
                    if _use_bg_merge:
                        hres, recd, _pub_b = run_bg_sharded_capture_and_publish(
                            l=l, layer=layer, ex=ex, par=par, cap_coord=cap_coord, cap_merger=_cap_merger,
                            pending=pending, lead_work_fn=lead_work, coverage_file_fn=coverage_file,
                            capd=capd, pfx=arch.layer_prefix(l), hsrc=hsrc, ctx=ctx,
                            store=SharedChunkStore(f"L{l:03d}", lead=False, part_saver=None),
                            sig=sig, n_gpus=_dense_shard_n_gpus(), allow_dshards=bool(a.expert_workers and not up_on),
                            capture_spill=bool(a.capture_spill), save_dense_fn=save_dense_task,
                            save_calls_fn=_save_calls_file, log=log,
                        )
                        calls_max[0] = max(calls_max[0], _pub_b)
                        _bg_published = True
                        if recd is not None and "pool" in streams:
                            state["coverage"][str(l)] = cover_summary(
                                recd.n_base, recd.counts, recd.stop_at, recd.ntok_base, recd.ntok
                            )
                    else:
                        _idle_cap_fn = make_capture_idle_work(pending, lead_work) if (cross_pipe and pending) else None
                        hres, recd = cap_coord.sharded_capture(l, layer, ex, par, app=(ai if looped else None), idle_work_fn=_idle_cap_fn)
                        if recd is not None:
                            coverage_file(l, recd.per_call, ai if looped else None)
                            if "pool" in streams:
                                key_cov = f"{l}.a{ai}" if looped else str(l)
                                state["coverage"][key_cov] = cover_summary(recd.n_base, recd.counts, recd.stop_at,
                                                                           recd.ntok_base, recd.ntok)
                else:
                    cap_ids = [streams["base"].ids]
                    if "long" in streams:
                        cap_ids.append(streams["long"].ids)
                    if "pool" in streams:
                        cap_ids.append(streams["pool"].ids)
                    with arch.ple_cache([l], *cap_ids):
                        _ps = prof.start("capture.base")   # FITQ_CONV_PROF (off: None)
                        run(streams["base"], a.calib_bs, with_up=fuse_up)
                        prof.stop(_ps)
                        if "t" in utap:   # before the long/pool/check rows: their forwards are not the tap's
                            utap["t"].remove()
                        if "long" in streams:
                            _ps = prof.start("capture.long")
                            run(streams["long"], long_bs, with_up=False)
                            prof.stop(_ps)
                        if recd is not None:   # routed tokens per expert and base+long batch (work directory: coverage plan)
                            coverage_file(l, recd.per_call, ai if looped else None)   # the recorder's counts per call
                        if hooks is not None:
                            hooks.remove()
                        if "pool" in streams:
                            _skip_pool_serial = bool(
                                not looped and not need_mtp_stream and not a.record_to
                                and last_pool_layer is not None and l > last_pool_layer
                            )
                            _stop_pool_serial = bool(
                                not looped and not need_mtp_stream and not a.record_to
                                and (l >= last_pool_layer if last_pool_layer is not None else l == last)
                            )
                            if recd is not None:
                                n_base, ntok_base = recd.counts.clone(), recd.ntok
                                recd.stop_at = resolve_moe_cover_stop_at(a.moe_cover_n, a.coverage, ex.gate_up_proj.shape[2])
                            if _skip_pool_serial:
                                if recd is not None and recd.stop_at is not None and int(recd.counts.min()) < int(recd.stop_at):
                                    raise RuntimeError(
                                        f"layer {l}: pool pass pruned via base routing counts, but actual min "
                                        f"{int(recd.counts.min())} < stop_at={int(recd.stop_at)}"
                                    )
                            else:
                                _ps = prof.start("capture.pool")
                                run(streams["pool"], a.calib_bs, stop_on_recd_done=_stop_pool_serial)
                                prof.stop(_ps)
                            if recd is not None:
                                key_cov = f"{l}.a{ai}" if looped else str(l)
                                cs = cover_summary(n_base, recd.counts, recd.stop_at, ntok_base, recd.ntok)
                                state["coverage"][key_cov] = cs
                                warn = format_coverage_warning(cs, key_cov)
                                if warn:
                                    log(f"  {warn}")
                                # (looped: one coverage record per application, the top-up counts each on its own)
                        elif recd is not None:
                            floor_n = resolve_moe_cover_stop_at(a.moe_cover_n, a.coverage, ex.gate_up_proj.shape[2])
                            cs = cover_summary(recd.counts, recd.counts, floor_n, recd.ntok, recd.ntok)
                            warn = format_coverage_warning(cs, f"{l}.a{ai}" if looped else str(l))
                            if warn:
                                log(f"  {warn}")
                        if recd is not None:
                            recd.remove()
                    _ps = prof.start("capture.hessians")
                    hres = hooks.result() if hooks is not None else None
                    if hooks is not None:
                        hooks.H.clear()
                        hooks = None
                        if dev.startswith("cuda"):
                            torch.cuda.empty_cache()
                    prof.stop(_ps)
                if fuse_up and "t" in utap:
                    _keep64 = {k for k, v in hres["H"].items() if v.dtype == torch.float64}
                    hres["up"] = upstream_report(l, utap.pop("t").result(h_n=hres.get("n"), keep_fp64=_keep64), hres)
                if (a.record_to and l in todo and not looped and hres is not None
                        and not (work / "layers" / f"L{l:03d}.pt").exists()):
                    capd.mkdir(parents=True, exist_ok=True)
                    save_dense_task(capd / f"L{l:03d}.dense.pt", hres)
                if ((a.expert_workers or a.record_to) and recd is not None and l in todo and not looped
                        and not _bg_published and not (work / "layers" / f"L{l:03d}.pt").exists()):
                    _d_store_s = SharedChunkStore(f"L{l:03d}", lead=False, part_saver=None) if (a.pipeline or moe_cross_pipe) else None
                    calls_max[0] = max(calls_max[0], publish_moe_tasks_maybe_dshards(
                        capd=capd, l=l, layer=layer, pfx=arch.layer_prefix(l), hres=hres, calls=recd.calls,
                        hsrc=hsrc, ctx=ctx, store=_d_store_s, sig=sig, n_gpus=_dense_shard_n_gpus(),
                        save_dense=bool((a.pipeline or moe_cross_pipe) and not a.record_to and multi_plan is None),
                        allow_dshards=bool(a.expert_workers and not up_on and not a.record_to and multi_plan is None),
                        capture_spill=bool(a.capture_spill),
                        save_dense_fn=save_dense_task, save_calls_fn=_save_calls_file, log=log,
                    ))
            if l in todo and a.record_to:   # recorded, nothing rounded: the manifest names the layer last
                record_layer(capd, rec_inputs, converter_version(), f"L{l:03d}", dict(
                    coverage=state["coverage"].get(str(l)), calls=len(recd.calls) if recd is not None else 0,
                    calls_bytes=sum(s["bytes"] for s in recd.calls.shards) if recd is not None else 0,
                    **({"capture_shards": a.capture_shards} if shards else {}),   # fitq.convert.runtime.capshard (K > 1 only)
                    dead_neurons=dead.seen.get(f"layer {l}"), package=package_hashes(), time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
                clock.progress(layers_done(), 0)
                if shared_expert_store is not None:
                    shared_expert_store.unlink_layer(f"L{l:03d}")
                log(f"layer {l}: recorded in {time.time() - tc:.0f}s ({capd})")
            elif l in todo and (a.pipeline or moe_cross_pipe) and recd is not None and not (work / "layers" / f"L{l:03d}.pt").exists():
                if not up_on:
                    worker_coord.put_layer(l, layer)
                pending.append(l)   # rounded by card workers and by this process's window (pipeline_wait)
                state.setdefault("layers", {})[str(l)] = LayerStatus.CAPTURED_PENDING.value
                clock.progress(layers_done(), 0)
                log(f"layer {l}: captured in {time.time() - tc:.0f}s, open layers {pending}")
            elif l in todo and (a.pipeline or dense_cross_pipe) and not up_on and ex is None and not (work / "layers" / f"L{l:03d}.pt").exists():
                capd.mkdir(parents=True, exist_ok=True)
                save_dense_task(capd / f"L{l:03d}.dense.pt", hres)
                pending.append(l)   # whole-layer dense task (100% 0-bit identical to 1-GPU lockstep batching)
                state.setdefault("layers", {})[str(l)] = LayerStatus.CAPTURED_PENDING.value
                clock.progress(layers_done(), 0)
                log(f"layer {l}: captured in {time.time() - tc:.0f}s, open dense layers {pending}")
            elif l in todo and not last_of_l:   # looped: an earlier application of l: its statistics kept for the last
                loop_save(l, ai, hres, recd.calls if recd is not None else None, ex=ex)
                state.setdefault("layers", {})[str(l)] = LayerStatus.LOOP_PARTIAL.value
                clock.progress(layers_done(), 0)
                log(f"layer {l} application {ai}: captured in {time.time() - tc:.0f}s (rounded after its last)")
            elif l in todo:
                calls = recd.calls if recd is not None else None
                prior_etap = prior_etap_apps = None
                if looped:   # the sums over every application of l (the earlier ones from the work directory)
                    hres, calls, prior_etap, prior_etap_apps = loop_merge(l, ai, hres, calls, ex)
                    if (a.expert_workers and calls is not None
                            and not (work / "layers" / f"L{l:03d}.pt").exists()):
                        capd.mkdir(parents=True, exist_ok=True)
                        if prior_etap is not None:
                            atomic_write_json(
                                capd / f"L{l:03d}.etap.json",
                                {"etap_dir": str(prior_etap), "sig": sig, "apps": prior_etap_apps},
                            )
                        calls_max[0] = max(calls_max[0], _save_calls_file(calls, capd / f"L{l:03d}.calls.pt", a.capture_spill))
                use_async_l = bool(not up_on and not layer_diag_on and not a.record_to and not multi_plan)
                def _on_layer_committed(_nw, _l=l, _last=last_of_l, _par=par, _ai=ai):
                    state["hout"] = hout_state()
                    save_state()
                    if not cross_pipe:
                        _reclaim_step_streams(_par, _ai)
                    _prune_internal_hout(f"layer{_l:03d}.pt", str(_l), work / "layers" / f"L{_l:03d}.pt", last_of_layer=_last)
                if (_shx_prepop is not None and nxt_l is not None and nxt_l != l
                        and not (work / "layers" / f"L{nxt_l:03d}.pt").exists()):
                    _shx_prepop.submit(nxt_l)
                with clock.phase("rounding"):
                    _ps = prof.start("lead.quantise_layer")
                    nw = quantise_layer(l, layer, hres, calls, defer=bool(a.expert_workers and not looped and multi_plan is None),
                                        prior_etap=prior_etap, prior_etap_apps=prior_etap_apps,
                                        async_commit=use_async_l,
                                        on_committed=(_on_layer_committed if use_async_l else None))
                    prof.stop(_ps)
                if nw is None:   # expert chunks still with card workers: assembled after a later layer
                    pending.append(l)
                    state.setdefault("layers", {})[str(l)] = LayerStatus.CAPTURED_PENDING.value
                    nw = 0
                elif not _committer.has_inflight:
                    assembled_this_step.append((l, last_of_l))
                clock.progress(layers_done(), nw)
            if up_on:   # the compressed stream through this layer (decoded records; resumable: written before the state)
                with clock.phase("capture"):
                    _ps = prof.start("capture.comp_advance")
                    comp_advance(l, layer, par)
                    prof.stop(_ps)
            del hooks, recd, layer, ex
            if not _hin_hit:
                stream_rec = cap_coord.last_stream_receipts if shards else build_serial_stream_receipts(
                    ai + 1, 1 - par, serial_receipts, streams, trimmed_names=serial_trimmed)
                record_committed_stream_state(state, stream_rec)
                for _sn in (set((stream_rec or {}).get("streams") or ()) | ({"comp"} if up_on else set())):
                    if _sn in streams and isinstance(getattr(streams[_sn], "created", None), dict):
                        streams[_sn].created[1 - par] = False
                if sidecar_store is not None:
                    sidecar_store.record_committed_sidecars(
                        state, cap_coord.last_sidecar_receipts if shards else serial_sidecar_receipts)
            state.update(next=ai + 1, parity=1 - par)
            _elastic.sync_pending(pending)
            _ps = prof.start("lead.assemble")
            for j in list(pending):
                if cross_pipe:
                    lead_assemble(j)
                else:
                    finish_layer(j, block=False)
                    if j not in pending and not _committer.has_inflight:
                        assembled_this_step.append((j, True))
            prof.stop(_ps)
            done = f"layer {l} application {ai}" if looped else f"layer {l}"
        free_cuda_mem(torch.device(dev), min_free_gib=16.0)
        if not _committer.has_inflight or cross_pipe:
            state["hout"] = hout_state()
            save_state()
            _reclaim_step_streams(par, ai)
        for _pl, _pl_last in assembled_this_step:
            _prune_internal_hout(f"layer{_pl:03d}.pt", str(_pl), work / "layers" / f"L{_pl:03d}.pt", last_of_layer=_pl_last)
        if shards:   # the layer step is saved: its slices' partials and comp_advance slices are not needed
            _ld = capshard.layer_dir(shard_root, l, ai if looped else None)
            capshard.cleanup_accum(_ld)
            shutil.rmtree(_ld, ignore_errors=True)
            shutil.rmtree(capshard.comp_dir(shard_root, l), ignore_errors=True)
        if looped and last_of_l:   # only after the state is past layer l's last application: a kill before this
            _committer.flush()
            drop_loop_state(work, l, capd)   # save reruns that application, and its merge needs the earlier ones' files
        t_layer.append(time.time() - t1)
        _elastic.record_capture_wall(max(0.01, time.time() - tc), slice_secs_by_pid=(cap_coord.last_capture_slice_secs if shards else None))
        _elastic.sync_pending(pending)
        layer_prog.record(t_layer[-1], done=state["next"])
        _pstat = layer_prog.format_status(state["next"])
        log(f"{done}: {t_layer[-1]:.0f}s" + (f" ({_pstat})" if _pstat else ""))
        prof.dump(work / "prof" / f"lead_{os.getpid()}.json")
    arch.offload_phase = "full"
    _elastic.refresh(window=1, pending_count=len(pending))

    _committer.flush()
    if role == RunRole.LEAD_RECORD:   # every --layers layer recorded (recording.json); rounding is the --round-from runs' job
        set_phase(RunPhase.RECORDED)
        log(f"--record-to {capd}: layers {sorted(recording_manifest(capd)['layers'])} recorded")
        return
    if pending:
        set_phase(RunPhase.DRAIN_PENDING)
    if cross_pipe and pending:   # the capture is through: drain every open layer
        pipeline_wait(pending, 1, lead_work, lead_assemble, lead_idle)
        worker_coord.clear_layer()
        _committer.flush()
        state["hout"] = hout_state()
        save_state()
    for l in list(pending):
        finish_layer(l, block=True)
        _committer.flush()
        state["hout"] = hout_state()
        save_state()
        _prune_internal_hout(f"layer{l:03d}.pt", str(l), work / "layers" / f"L{l:03d}.pt", last_of_layer=True)
    worker_coord.clear_layer()
    from fitq.convert.enc.pmvit import clear_workspaces
    clear_workspaces()
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
    if a.dense_only:
        set_phase(RunPhase.DENSE_CHECKED)
        log(f"--dense-only: layers {a.layers} checked (work/quality.json), no file written")
        return
    if partial and a.with_ends and max(todo) != L - 1:
        raise SystemExit(f"--with-ends needs the last decoder layer ({L - 1}) in --layers (the MTP block and the "
                         f"output layer read its output)")
    if partial:
        log(f"layers {a.layers}: partial file ({'with' if a.with_ends else 'no'} MTP, output layer and embedding; "
            f"meta.partial lists the layers; readers refuse it unless asked)")
    par = state["parity"]
    # ---- MTP block (--mtp packed4 or --mtp CODE[:EFFORT]): calibrated on the trunk's final
    # hidden states, rounded by role with the MTP code whatever --bits is
    if ends_too and arch.has_mtp and mtp_choice is not None and not (work / "layers" / "MTP.pt").exists():
        set_phase(RunPhase.MTP)
        ctx_m = _mtp_ctx(ctx, mtp_choice, a, force_onesided=_fh_no_mtp, mtp_experts_choice=mtp_experts_choice)
        m = arch.build_mtp()
        exm = arch.experts(arch.mtp_layer(m))
        ml, kp = arch.mtp_records   # record layer field (-1 for 'mtp.' names) and the module prefix of its layer
        dead.layer(dead_neurons.label(ml, kp), exm)
        hooks = HessianHooks(m)
        recd = (ExpertRecorder(exm, spill=spill_dir(tdir / "capture", "MTP") if a.capture_spill else None,
                               ad_cap=int(getattr(a, "ad_cap", 0) or 0), shares=cds.on) if exm is not None else None)

        from fitq.convert.ends import run_mtp_stream

        def run_m(st: Stream, row_bs: int = a.calib_bs):
            run_mtp_stream(arch, m, st, par, row_bs, dev, hooks=hooks, recd=recd, sidecar_store=sidecar_store)

        with clock.phase("capture"):
            run_m(streams["base"])
            if "long" in streams:
                run_m(streams["long"], row_bs=long_bs)
            hooks.remove()
            if "pool" in streams and recd is not None:
                n_base, ntok_base = recd.counts.clone(), recd.ntok
                recd.stop_at = a.moe_cover_n or 2 * exm.gate_up_proj.shape[2]
                run_m(streams["pool"])
                state["coverage"]["mtp"] = cover_summary(n_base, recd.counts, recd.stop_at, ntok_base, recd.ntok)
            if recd is not None:
                recd.remove()
            hres_m = hooks.result()
            hooks.H.clear()
            hooks = None
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
        if a.expert_workers and exm is not None:
            _save_calls_file(recd.calls, tdir / "capture" / "MTP.calls.pt", a.capture_spill)
        hm = hsrc.mtp() if (hsrc is not None and not _fh_no_mtp) else {"dense": None, "experts": None}
        with clock.phase("rounding"):
            # parts like a decoder layer (<work>/layers/MTP.parts: 'dense' + expert chunks): the block's 512 experts
            # at the 4-bit code take longer than one job (Flash-Next); resumed parts give the same result
            store_m = SharedChunkStore("MTP", lead=True) if a.expert_workers else ChunkStore("MTP")
            got = store_m.load("dense")
            if got is None:
                store_m.before()
                got = dict(zip(("records", "stats", "orig"),
                               round_dense(m, ml, st.drafting["prefix"], "MTP", hres_m, hm["dense"] or None, ctx_m, log)))
                store_m.save("dense", got)
            records, stats, mo = got["records"], got["stats"], got["orig"]
            ctx_m.signs_done.update(r.key for r in records if isinstance(r, SignVector))
            mo2 = None
            if exm is not None:
                shared_dn_mtp = shared_down_hout_from_dense(
                    hm.get("dense"), int(exm.gate_up_proj.shape[2]), st, ml, kp=kp
                )
                r2, s2, mo2 = cds.measured(round_experts)(exm, ml, st.drafting["prefix"] + kp, "MTP", kp,
                                                          recd.calls, hm["experts"],
                                                          ctx_m, log, tap_chunk=a.tap_chunk, chunks=store_m,
                                                          shared_down_hout=shared_dn_mtp,
                                                          n_workers_hint=(_dense_shard_n_gpus() if a.expert_workers else 1))
                del shared_dn_mtp
                records += r2
                stats.update(s2)
        for r in records:
            if hasattr(r, "role"):
                r.role = "mtp"
        nw_m = _commit_layer("MTP", records, stats, mo, mo2, use_prepacked=True, layer_key="MTP")
        clock.progress(weights=nw_m)
        state["hout"] = hout_state()
        save_state()
        _prune_internal_hout("mtp.pt", "MTP", work / "layers" / "MTP.pt", last_of_layer=True)
        del m, exm, hooks, recd, records
        clear_workspaces()
        free_cuda_mem(torch.device(dev))
    if _shx_prepop is not None:
        _shx_prepop.close()
    if shared_expert_store is not None and not a.worker:
        shared_expert_store.cleanup()
    # ---- ends (lm_head + embedding), pre-table scratch reclaim, host-side lookup tables (PLE / Engram), and assembly
    tables = [k for k in sorted(arch.ck.map) if st.classify(k)[0] == "table"]
    from fitq.convert.ends import convert_ends
    if ends_too:
        if not _head_is_done():
            set_phase(RunPhase.HEAD)
        with clock.phase("rounding"):
            head_store = SharedChunkStore("HEAD", lead=True) if a.expert_workers else ChunkStore("HEAD")
            ends = convert_ends(arch, streams.get("base"), par, ctx, a, log, head_choice=head_choice,
                                store=head_store, emb_rec=embedding_record(),
                                head_cap_dir=(capd / "HEAD.dshards") if a.expert_workers else None,
                                sig=sig, long_stream=streams.get("long"), long_bs=long_bs,
                                sidecar_store=sidecar_store)
            atomic_write_json(work / "layers" / "HEAD.done", {"sig": sig, "done": True})
            state["head_done"] = True
            if a.expert_workers and a.vision not in ("exact", "omit", "int8", "plain8", "int8row"):
                from fitq.convert.vision_cache import prequantize_vision_sharded
                prequantize_vision_sharded(
                    arch, st, a, SharedChunkStore("VISION", lead=True), capd / "VISION.dshards", sig, log, dev=dev,
                )
            set_phase(RunPhase.TABLES if tables else RunPhase.WRITE)
    else:
        ends = {"records": [], "stats": {}}
        set_phase(RunPhase.WRITE)
    clear_workspaces()
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()

    # Reclaim streams (+ capture + remaining internal hout) BEFORE encode_tables writes TABLE.parts/.
    if not a.keep_work and not partial and not a.record_to and not a.round_from:
        _reclaim_pre_assembly_scratch(
            work=work, tdir=tdir, capd=capd, folder=folder, model_dir=Path(a.model), streams=streams, hsrc=hsrc,
            hout_dir=hdir, hout_internal=hout_internal, round_from=getattr(a, "round_from", None),
            record_to=getattr(a, "record_to", None), keep_work=bool(a.keep_work), partial=bool(partial), log=log,
        )

    tbl_unique_leaf = encode_tables(arch, st, tables, a, dev, clock, ChunkStore, log) if ends_too else (
        len({k.split(".")[-2] for k in tables}) == len(tables)
    )
    if ends_too and tables:
        set_phase(RunPhase.WRITE)
    release_unified_cuda_cache(dev)

    _mo.dispatch_assemble(
        multi_plan, assemble_fn=assemble_and_write, cleanup_fn=_cleanup_work_after_verify, save_state_fn=save_state,
        a=a, arch=arch, st=st, tables=tables, tbl_unique_leaf=tbl_unique_leaf, work=work, tdir=tdir, capd=capd,
        folder=folder, out=out, todo=todo, partial=partial, ends_too=ends_too, par=par, streams=streams, ctx=ctx,
        choice=choice, rec=rec, role_choice=role_choice, width_choice=width_choice, mtp_choice=mtp_choice,
        head_choice=head_choice, prot=prot, state=state, sig=sig, model_id=model_id, text=text, cov=cov,
        model_sums=model_sums, trim=trim, precision=precision, hsrc=hsrc, clock=clock, dev=dev, t0=T0,
        chunk_store_cls=ChunkStore, shared_chunk_store_cls=SharedChunkStore, embedding_record=embedding_record,
        atomic_write_json=atomic_write_json, log=log, verify_prepacked=resumed, hout_dir=hdir,
        hout_internal=hout_internal, ends=ends, on_done=lambda: set_phase(RunPhase.DONE))


if __name__ == "__main__":
    from fitq.convert.runtime.stage_exit import run_stage_main

    run_stage_main(main)   # ensure a failed stage exits even if a worker thread is blocked
