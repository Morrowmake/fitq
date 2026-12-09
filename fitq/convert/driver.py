# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Low-level FITQ converter driver (for high-level end-to-end conversion, prefer ``fitq quantize``).

    python -m fitq.convert.driver --model DIR --text DIR --bits 2|2.5|3|3.5|4|5|6 --out FOLDER [--coverage DIR] [options]

Converts a Hugging Face safetensors checkpoint into a self-contained FITQ model folder
(``model.fitq`` + byte-exact tokenizer, chat template, and config files), layer by layer
(one decoder layer on GPU at a time, calibration hidden states streamed on host disk).
``--mode inmemory --chunk-layers K`` keeps K consecutive layers in memory with bit-identical output.
Resumable: rerun the exact same command; changed inputs or options are refused loudly.

Per layer: (1) run the unquantized layer over calibration rows to collect input Hessians (and
routed-expert activations + optional coverage pool for MoE); (2) round every packed/plain linear
and routed expert with two-sided or one-sided block LDLQ; (3) save verified layer records.
After the decoder trunk: quantize the output head (plain 8-bit by default) and token embedding
(int8 rows by default), copy remaining exact tensors, and assemble ``model.fitq``.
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
import subprocess
import sys
import time
import types
from pathlib import Path

import torch

from fitq.convert.runtime import capshard
from fitq.convert.runtime import prof
from fitq.format.codes import canonical_value
from fitq.convert.runtime.streamio import stream_reader, stream_writer
from fitq import __version__ as fitq_version
from fitq.convert.runtime.version import deploy_record, package_digest, package_hashes, version as converter_version

HERE = Path(__file__).resolve().parent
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
    _cleanup_work_after_verify,
    _reclaim_pre_assembly_scratch,
    assemble_and_write,
    encode_tables,
    prune_internal_hout_file,
    table_key,
)
from fitq.convert.cli_args import (
    CHUNKING,
    CODE_OPTS,
    DEFAULTS,
    END_NAMED,
    FIXED,
    GPTQ_V2_KEYS,
    KIND_DEFAULTS,
    MAX_BATCH_TOKENS,
    MOE_KEEP_10,
    REFERENCE_OPTS,
    _GptqV2Action,
    _bits_arg,
    _mtp_ctx,
    _positive_int_arg,
    apply_model_recipe,
    banner,
    code_set_of,
    effective_hout_experts,
    effective_moe_experts,
    effective_moe_keep,
    ends_choice,
    ends_value,
    exact_stored,
    fp32_ieee,
    hout_expect,
    kind_defaults,
    layer_set,
    model_defaults,
    parser,
    read_only_refusals,
    recipe_of,
    role_checks,
    role_choices,
    role_code_table,
    set_l1,
    vision_record,
)
from fitq.convert.runtime.workers import (
    PLACEMENT,
    RECORDING,
    WORKER_EXIT_PHASES,
    WORKERS_DIR,
    LayerStatus,
    RunPhase,
    RunRole,
    Stream,
    TaskStatus,
    check_placement,
    claim_file,
    claim_owner,
    file_tensor,
    floor_shortfalls,
    is_claimable,
    lead_may_claim,
    live_workers,
    load_dense_task,
    parse_floor,
    pid_alive,
    pipeline_wait,
    proc_start,
    record_layer,
    recording_manifest,
    registered_since,
    resolve_run_role,
    restore_layer_stats,
    same_obj,
    save_dense_task,
    save_part,
    stream_roots,
    task_status,
    unallocated,
    worker_beat,
)


def main(argv=None, *, hout_legacy: str | None = None):
    """CLI entry. hout_legacy: TEST-ONLY (A1 regressions, tests/legacy_convert.py): an earlier run's output-statistics
    directory without manifest; not a converter option."""
    a = parser().parse_args(argv)
    if getattr(a, "low_disk", False) and a.keep_work:
        raise SystemExit(
            "--low-disk and --keep-work are mutually exclusive: --low-disk deletes layer checkpoints during final assembly"
        )
    if (Path(a.model) / "TRIM.json").exists() and (a.record_to or a.round_from or a.layers or a.with_ends
                                                   or a.dense_only):
        raise SystemExit("cut checkpoint (TRIM.json): a whole run only (no --record-to / --round-from / --layers / "
                         "--with-ends / --dense-only)")
    from fitq.format.codes import set_snapshot
    set_snapshot(code_set_of(a))   # before any code choice: the 0.2 codes and widths exist only in a 0.2 / 1.0 run
    a.hout_legacy = hout_legacy
    from fitq.convert.enc import pmvit
    pmvit.TRUNC_RERUN = a.trunc_rerun
    if a.spot_every < 1:
        raise SystemExit(f"--spot-every {a.spot_every}: must be >= 1")
    pmvit.SPOT_RULE, pmvit.SPOT_EVERY, pmvit.SPOT_LOG = a.spot_rule, a.spot_every, a.spot_log
    torch.set_num_threads(a.threads)
    precision = fp32_ieee()
    from fitq.convert.arch import load_arch
    from fitq.convert.settings import for_model
    st = for_model(a.model, a.model_settings)
    apply_model_recipe(a, st, argv)
    kind_defaults(a, st, argv)
    from fitq.convert.runtime.atomic import atomic_torch_save, atomic_write_json
    from fitq.convert.capture import (ExpertRecorder, HessianHooks, UpstreamTap, _mm32, cover_summary, drop_spill,
                          format_coverage_warning, load_calls, merge_results, spill_dir)
    from fitq.format.codes import CodeChoice, default_code, resolve_effort
    from fitq.convert.runtime.build import sources as kernel_sources
    from fitq.format.hadamard import Rotations
    from fitq.convert.layer import LayerCtx, round_dense, round_experts, shared_down_hout_from_dense
    from fitq.format.records import MXFP8Tensor, NVFP4Tensor, PackedTensor, Plain6Tensor, Plain8Tensor, SignVector
    from fitq.convert.sources import HoutSource, InputError, load_coverage, load_text, ids_sha256
    # the stored matrices (progress counts their weights; nvfp4 / mxfp8: kept as released, not rounded)
    stored = (PackedTensor, Plain8Tensor, Plain6Tensor, NVFP4Tensor, MXFP8Tensor)
    for k in FIXED:   # constants of the recipe, recorded with the options (no switch)
        setattr(a, k, DEFAULTS[k])
    if a.tap_chunk < 1 or a.tap_chunk % a.expert_chunk:   # part keys (finish_layer, workers): whole parts per tap
        raise SystemExit(f"--tap-chunk {a.tap_chunk}: a positive multiple of the {a.expert_chunk} experts of a part")

    from fitq.format.container import FILE_EXT, WEIGHTS_NAME
    folder = Path(a.out)
    if folder.suffix == FILE_EXT or (folder.exists() and not folder.is_dir()):
        raise SystemExit(f"--out is the model folder (it gets {WEIGHTS_NAME} and the tokenizer / config files), "
                         f"got {folder}")
    out = folder / WEIGHTS_NAME
    work = Path(a.work) if a.work else folder.with_name(folder.name + ".work")
    work.mkdir(parents=True, exist_ok=True)
    a.work_dir = str(work)
    # a card worker registers at once (<work>/workers), before its minutes of loading: the pipelined lead leaves open
    # work to live, recently active workers, loading ones included (lead_may_claim); not --swap-verify (a scratch copy)
    registered = bool(a.worker and a.swap_verify is None)
    if registered:
        worker_beat(work, T0)
    if prof.ON:   # FITQ_CONV_PROF: every process's section times at exit (workers too), the lead's also per layer
        atexit.register(prof.dump, work / "prof" / f"{'worker' if a.worker else 'lead'}_{os.getpid()}.json")
    tdir = Path(a.transient) if a.transient else work   # transient layer data (--transient)
    tdir.mkdir(parents=True, exist_ok=True)
    # the recorded expert calls and dense tasks: <transient>/capture, or a recording (--record-to / --round-from)
    capd = Path(a.record_to or a.round_from) if (a.record_to or a.round_from) else tdir / "capture"
    if a.record_to and a.round_from:
        raise SystemExit("--record-to and --round-from are exclusive (record once, then round from the recording)")
    if (a.record_to or a.round_from) and (a.mode != "streamed" or not a.layers or a.with_ends
                                          or (a.dense_only and not a.round_from)):
        raise SystemExit("--record-to / --round-from: --mode streamed with --layers (no --with-ends; --dense-only only "
                         "with --round-from: a layer's dense parts rounded from its recorded statistics, experts kept)")
    if a.record_to and (not a.capture_spill or (a.worker and a.capture_shards < 2)):
        raise SystemExit("--record-to: needs --capture-spill (the calls go to the recording as shards); one process "
                         "records (no --worker), or with --capture-shards K > 1 the lead and --worker processes that "
                         "take capture slices only")
    if a.mode == "inmemory" and a.chunk_layers < 1:
        raise SystemExit("--chunk-layers must be >= 1")
    if a.capture_spill and a.mode != "streamed":
        raise SystemExit("--capture-spill: --mode streamed only (the in-memory chunks record their calls in memory)")
    if a.hout_labels < 1:
        raise SystemExit(f"--hout-labels {a.hout_labels}: must be >= 1")
    try:   # an --end / --effort the code does not have (e.g. --end widened with a constrained-only code)
        base_code = a.code or default_code(a.bits)
        choice = CodeChoice(base_code, resolve_effort(base_code, a.effort), a.end, a.kernel)
    except ValueError as e:
        raise SystemExit(f"--code / --bits / --effort / --end: {e}") from None
    if abs(float(choice.bits_per_weight) - float(a.bits)) > 1e-6:
        raise SystemExit(f"--code {choice.name} is a {choice.bits_per_weight}-bit code, --bits is {a.bits}")
    set_l1(a, choice)
    mtp_choice = ends_choice("mtp", a.mtp, a.kernel)
    if a.mtp_code:   # --mtp packed4 with an explicit 4-bit code
        if a.mtp != "packed4":
            raise SystemExit("--mtp-code: only with --mtp packed4")
        mtp_choice = ends_choice("mtp", a.mtp_code, a.kernel)
        if getattr(mtp_choice, "bits_per_weight", None) != 4:
            raise SystemExit(f"--mtp-code {a.mtp_code}: packed4 takes a 4-bit code")
    mtp_choice = None if mtp_choice in ("asshipped", "omit") else mtp_choice   # a CodeChoice: the drafting block packed
    head_choice = ends_choice("head", a.head, a.kernel)
    head_choice = None if head_choice == "plain8" else head_choice   # None: plain 8-bit; "plain6"; or a CodeChoice
    if a.head == "plain6" and code_set_of(a) != "0.2":
        if code_set_of(a) == "1.0":
            raise SystemExit("--head plain6: plain6 is retired in FITQ 1.0 (0.2 only); use t6")
        raise SystemExit("--head plain6: the plain 6-bit kind is FITQ 0.2 (--format 0.2)")
    # the lookup tables' and the embedding's storage: a kind name or a CodeChoice (rows in that code)
    a.table_choice, a.embedding_choice = ends_choice("table", a.table, a.kernel), ends_choice("embedding", a.embedding,
                                                                                             a.kernel)
    for opt, c in (("table", a.table_choice), ("embedding", a.embedding_choice)):
        if c == "int6row" and code_set_of(a) == "1.0":
            raise SystemExit(f"--{opt} int6row: int6row is retired in FITQ 1.0 (0.2 only); use int8row or t6")
        if isinstance(c, CodeChoice) and c.bits_per_weight != 4 and code_set_of(a) not in ("0.2", "1.0"):
            raise SystemExit(f"--{opt} {c.name}: rows in a code other than a 4-bit one are the FITQ 0.2 kind packedrow "
                             f"(--format 0.2)")
    role_choice = role_choices(a, choice, st)
    rec = recipe_of(a, choice, st)
    banner(rec)
    dev = a.device
    arch = load_arch(
        a.model,
        dev,
        settings=st,
        offload_experts=a.offload_experts,
        offload_expert_chunk=a.offload_expert_chunk,
    )
    arch.offload_log = log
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
    sched = list(getattr(arch, "schedule", None) or [(j, 0) for j in range(arch.n_layers)])
    looped = [j for j, _ in sched] != list(range(arch.n_layers))
    if looped:
        bad = [s for s, on in (("--mode inmemory", a.mode != "streamed"),
                               ("--pipeline", a.pipeline), ("--record-to", a.record_to),
                               ("--round-from", a.round_from),
                               ("--upstream-lambda / --upstream-rho", up_on), ("--layers", a.layers),
                               ("--layer-diag / --quality-rows > 0 (pass --quality-rows 0)",
                                bool(a.layer_diag or a.check_text is not None or a.dense_only) and a.quality_rows > 0)) if on]
        if bad:
            raise SystemExit(f"{st.name}: looped layers ({len(sched)} applications of {arch.n_layers} layers) are "
                             f"converted by streamed mode (--expert-workers / --worker / --capture-shards / "
                             f"--capture-spill allowed); not built for them: {', '.join(bad)}")
    from fitq.convert.protect import plan as protect_plan
    prot = protect_plan(a, arch, choice, role_choice, mtp_choice, head_choice, a.table_choice, a.embedding_choice,
                        log=log)
    if prot is None:         # --protect auto / off on a model whose settings have no protect constants: no-op
        if a.protect == "auto":
            log(f"protect auto: model settings {st.name} define no protect constants; defaulting to off (no-op)")
        else:
            log(f"protect off: the model settings {st.name} have no protect constants (no would-protect log)")
    else:
        if prot.mode != "off":   # recorded only when on: --protect off keeps the files (and signatures) before the rule
            rec["protect"] = prot.record()
        log(f"protect {prot.mode}: file estimate {prot.file_bytes / 1e9:.2f} GB, tiny < {prot.tensor_frac:g} per "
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
    if code_set_of(a) in ("0.2", "1.0"):   # refuse legacy read-only codes for new files
        bad = read_only_refusals([("--code", choice), ("--mtp", mtp_choice), ("--head", head_choice),
                                  ("--table", a.table_choice), ("--embedding", a.embedding_choice)]
                                 + [(f"--role-code {r}=", c) for r, c in role_choice.items()]
                                 + [("--width-map", c) for c in width_choice.values()]
                                 + ([("--protect floor", prot.floor_choice)] if prot is not None else []))
        if bad:
            raise SystemExit(f"{', '.join(bad)}: legacy read-only code refused in FITQ 1.0; use t4 for 4 bits")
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
                f"(required for plain8/plain6/packed codes); use --head int8row or --head exact"
            )
    from fitq.format.codes import LOWBIT_GATE_WEIGHTS
    from fitq.convert.widthmap import lowbit_weights
    nlow = lowbit_weights(arch.ck, choice, role_choice, width_choice,
                          ends={"mtp": mtp_choice, "mtp_experts": mtp_choice, "mtp_fc": mtp_choice, "head": head_choice,
                                "table": a.table_choice, "embedding": a.embedding_choice})
    if nlow > LOWBIT_GATE_WEIGHTS and not a.allow_lowbit:
        raise SystemExit(f"{nlow / 1e9:.2f}e9 weights at 2 / 2.5 bits exceeds safety limit {LOWBIT_GATE_WEIGHTS:.0e}; "
                         f"pass --allow-lowbit to override")
    if nlow:
        log(f"2 / 2.5-bit weights in this run: {nlow / 1e9:.3f}e9" + (" (--allow-lowbit)" if a.allow_lowbit else ""))
    if a.width_map:   # in the recipe, so in the signature
        rec["width_map"]["choices"] = width_record(width_choice, width_units(arch.ck), st)
    from fitq.convert.runtime.version import sampletext_root
    a.sampletext_root = sampletext_root(a.sampletext_root)   # given, else deployed / installed fitq.text package
    if a.sampletext_root is None and (a.text is not None or a.coverage not in (None, "none", "legacy-tail")):
        from fitq.site import SiteError, value
        try:
            a.sampletext_root = value("roots", "sampletext_pkg")
        except SiteError:
            a.sampletext_root = None
    st_root = Path(a.sampletext_root) if a.sampletext_root else None
    ids, text = load_text(a.text, a.text_legacy, a.model, st_root, row_len=a.row_len)
    if a.calib_bs * int(ids.shape[1]) > MAX_BATCH_TOKENS:
        raise SystemExit(f"--calib-bs {a.calib_bs} x rows of {int(ids.shape[1])} tokens = {a.calib_bs * int(ids.shape[1])} "
                         f"tokens per forward batch > {MAX_BATCH_TOKENS} (today's 8 x 2,048 = 16,384; measured on a 64 GB "
                         f"card at 16,384): give --calib-bs {max(1, MAX_BATCH_TOKENS // int(ids.shape[1]))} or less")
    if a.calib_n is not None:
        calib_n = a.calib_n
    elif arch.moe and a.coverage == "auto" and text.get("base_rows"):
        calib_n = int(text["base_rows"])
    elif not arch.moe or a.text_legacy is None:
        calib_n = int(ids.shape[0])
    else:
        calib_n = None
    if calib_n is None:
        raise SystemExit("--text-legacy with an MoE model: give --calib-n (the base rows; the rest is the top-up pool)")
    if calib_n > ids.shape[0]:
        raise SystemExit(f"--calib-n {calib_n} > {ids.shape[0]} text rows")
    base = ids[:calib_n]
    pool, cov = (load_coverage(a.coverage, text, ids, calib_n, a.model, st_root) if arch.moe
                 else (ids[:0], {"kind": "dense model"}))
    if arch.moe:
        extra = max(0, int(round((a.moe_cover_cap - 1.0) * calib_n)))
        pool = pool[:extra]
        cov["rows_cap"] = extra
    elif a.coverage is not None:
        raise SystemExit("--coverage is for MoE models only")
    rots = Rotations(a.seed, dev, a.rot_in_max, a.rot_out_max, tp_div=getattr(a, "tp_safe", 1))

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
    t_sum = time.time()
    model_files = arch.ck.files_sha256(work / "model_files.json", a.threads)
    log(f"weight files: sha256 of {len(model_files)} files ({time.time() - t_sum:.0f}s)")
    from fitq.site import SiteError, value as site_value
    try:
        sums_root = site_value("roots", "model_sums")
    except SiteError:
        sums_root = None
    if sums_root is not None:
        model_sums = arch.ck.verify_record(Path(sums_root) / f"{Path(a.model).name}.json", model_files)
        log(f"model directory = checksum record ({model_sums['files']} files, record {model_sums['record_sha256'][:12]})")
    else:
        model_sums = None
    sig_inputs = dict(recipe=rec, code=choice.describe(), kernels=kernel_sources(),
                      package={"version": fitq_version, "sha256": package_digest()},
                      precision=precision, mtp_code=mtp_choice.describe() if mtp_choice is not None else None,
                      **({"role_codes": {r: c if isinstance(c, str) else c.describe()
                                         for r, c in sorted(role_choice.items())}}
                         if role_choice else {}),   # --role-code only: default runs keep their signature
                      head_code=(head_choice.describe() if isinstance(head_choice, CodeChoice) else head_choice),
                      table_code=(a.table_choice.describe() if isinstance(a.table_choice, CodeChoice) else None),
                      **({"embedding_code": a.embedding_choice.describe()}   # --embedding CODE only
                         if isinstance(a.embedding_choice, CodeChoice) else {}),
                      model=model_id, model_files=model_files, text=pathfree(text), coverage=pathfree(cov),
                      calib_n=calib_n, mode=a.mode, chunk_layers=a.chunk_layers if a.mode == "inmemory" else None,
                      **({"capture_shards": a.capture_shards}   # --capture-shards K > 1 only: fitq.convert.runtime.capshard
                         if a.capture_shards > 1 else {}),
                      torch=torch.__version__, transformers=__import__("transformers").__version__)
    # --record-to / --round-from: the inputs that determine a layer's recording (the forward of the ORIGINAL model over
    # the text and pool rows, the pool's top-up rule, the position weights); equal in the recording and every run that
    # rounds from it. A run rounding from a recording carries its identity in the signature.
    rec_inputs = json.loads(json.dumps(dict(
        model=model_id, model_files=model_files, text=pathfree(text), coverage=pathfree(cov), calib_n=calib_n,
        precision=precision, dtype=str(arch.dtype), torch=torch.__version__,
        transformers=__import__("transformers").__version__,
        recipe={k: rec.get(k) for k in ("calib_bs", "moe_cover_cap", "moe_cover_n")},
        position_weights=rec.get("deviations", {}).get("position_weights")), default=str))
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
    if role in (RunRole.WORKER, RunRole.SWAP_VERIFY) and not state_p.exists():
        raise SystemExit(f"--worker: no conversion in {work} (start the lead with --expert-workers first)")
    if (a.write_procs is not None and a.write_procs < 1) or a.write_threads < 1:
        raise SystemExit(f"--write-procs {a.write_procs} --write-threads {a.write_threads}: each at least 1")
    swapped = None
    resumed = False
    if state_p.exists():
        resumed = True
        old = json.loads(state_p.read_text())
        if old["sig"] != sig:
            from fitq.convert.runtime import swap
            new_in, old_in = json.loads(json.dumps(sig_inputs, default=str)), old.get("inputs", {})
            srec = swap.load_record() if (a.swap_proof or a.swap_verify is not None) else None
            acc = swap.accept(old_in, new_in, srec) if srec is not None else None
            if acc is None or not acc["ok"]:
                diff = {k: "differs" for k in sig_inputs if json.dumps(old_in.get(k), sort_keys=True, default=str)
                        != json.dumps(sig_inputs[k], sort_keys=True, default=str)}
                raise SystemExit(f"--work {work} was written by another configuration / converter version: {diff}"
                                 + (f"; search swap refused: {acc['why']}" if acc is not None else ""))
            psha = None
            if a.swap_verify is None:   # a real resume: the switch-over proof on this run's own data
                pb = Path(a.swap_proof).read_bytes()
                why = swap.check_proof(json.loads(pb), old["sig"], new_in, srec, acc["used"])
                if why:
                    raise SystemExit(f"--swap-proof {a.swap_proof}: {why}")
                psha = hashlib.sha256(pb).hexdigest()
            swapped = dict(entries=acc["used"], files=acc["files"], proof_sha256=psha, converter=converter_version())
            sig = old["sig"]   # the run keeps its signature; the switch is recorded (state, file meta)
            log(f"search swap accepted ({', '.join(acc['used'])}): {len(acc['files'])} files differ from the run's "
                f"tree, all named in {swap.RECORD.name}" + ("" if psha is None else f"; proof {psha[:12]}"))
        old_had_phase = "phase" in old
        state.update(old)
        if not old_had_phase:
            state["phase"] = RunPhase.TRUNK.value
        state.setdefault("layers", {})
        state.setdefault("head_done", False)
        log(f"resuming at layer {state['next']} (phase {state['phase']})")
    if swapped is None:
        state["inputs"] = json.loads(json.dumps(sig_inputs, default=str))
    elif a.swap_verify is None:   # inputs stay the run's original ones; the switch once per tree in the record
        sw = state.setdefault("search_swap", [])
        if not any(s["files"] == swapped["files"] for s in sw):
            sw.append(dict(swapped, at_layer=state["next"], time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    if a.cover_policy:
        raise SystemExit("--cover-policy is not supported in this standalone release")

    def save_state():
        tmp = state_p.with_name("state.json.tmp")
        tmp.write_text(json.dumps(state))
        os.replace(tmp, state_p)

    def set_phase(ph: RunPhase) -> None:
        state["phase"] = ph.value
        if role not in (RunRole.WORKER, RunRole.SWAP_VERIFY):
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

    if role not in (RunRole.WORKER, RunRole.SWAP_VERIFY):   # the lead owns state.json (a worker never writes it)
        state["lead_boot"] = f"{os.getpid()}:{time.time():.6f}"
        save_state()
    L = arch.n_layers
    todo, partial = layer_set(a.layers, L)
    from fitq.convert.runtime.clock import Clock
    clock = Clock(work, dict(model=Path(a.model).name, moe=bool(arch.moe), bits=a.bits, code=choice.name,
                             effort=choice.effort, layers_total=len(todo)), dev, T0)
    atexit.register(clock.save)   # any exit: this job's wall time is booked ('other' for what no phase holds)

    # ---- output statistics
    if a.hout and a.hout_legacy:
        raise SystemExit("--hout and --hout-legacy are exclusive")
    ends_too = not partial or a.with_ends   # MTP block, output layer, embedding and the tensors outside the layers
    need_mtp_hout = bool(ends_too and arch.has_mtp and mtp_choice is not None
                         and not a.dense_only and role != RunRole.LEAD_RECORD)
    assembled_layers = {l for l in todo if (work / "layers" / f"L{l:03d}.pt").exists()}
    mtp_assembled = (work / "layers" / "MTP.pt").exists()
    all_hout_assembled = (len(assembled_layers) == len(todo)) and (not need_mtp_hout or mtp_assembled)
    rows_text = {"text_id": text.get("text_id"), "ids_sha256": text["ids_sha256"], "rows": calib_n,
                 "base_ids_sha256": ids_sha256(base)}
    hdir: Path | None = None
    hout_internal = False
    if a.rounding == "onesided":
        if a.hout or a.hout_legacy:
            raise SystemExit("--rounding onesided reads no output statistics: drop --hout")
        hsrc = None
    elif a.hout_legacy:
        hsrc = HoutSource(Path(a.hout_legacy), legacy=True)
    else:
        hdir = Path(a.hout) if a.hout else work / "hout"
        hout_internal = bool(a.hout is None or getattr(a, "hout_internal", False))
        if (resumed and hout_internal and all_hout_assembled
                and state.get("phase") in (RunPhase.TABLES.value, RunPhase.WRITE.value, RunPhase.DONE.value)
                and state.get("hout") is not None and not (hdir / "manifest.json").exists()):
            hsrc = None
        else:
            if not a.hout and not (hdir / "manifest.json").exists():
                if a.worker:
                    raise SystemExit("--worker: the output statistics are not built yet (start workers after the lead "
                                     "has built them)")
                # in a child process: the statistics need deterministic GPU algorithms (CUBLAS_WORKSPACE_CONFIG set before
                # CUDA starts), the conversion keeps the default cuBLAS settings of the reference stores (fitq/convert/hout_run.py)
                log(f"building output statistics in {hdir} (seed {a.hout_seed}, {a.hout_labels} label draw(s), {calib_n} "
                    f"rows; child process)")
                (work / "hout_in").mkdir(exist_ok=True)
                atomic_torch_save(base.clone(), work / "hout_in" / "ids.pt")
                atomic_write_json(work / "hout_in" / "text.json", rows_text)
                # this tree first; the caller's other entries kept after it (e.g. a newer transformers for a model type the
                # venv lacks: inkling2_loop needs >= 5.24)
                pp = [str(ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(ROOT)]
                env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONPATH=os.pathsep.join(pp))
                cmd = [sys.executable, "-m", "fitq.convert.hout_run", "--model", a.model, "--ids", str(work / "hout_in" / "ids.pt"),
                       "--text-json", str(work / "hout_in" / "text.json"), "--out", str(hdir), "--work",
                       str(tdir / "hout_work"), "--seed", str(a.hout_seed), "--hout-labels", str(a.hout_labels),
                       "--experts", effective_hout_experts(a), "--sums", a.hout_sums,
                       "--device", dev, "--offload-experts", a.offload_experts] + (
                       ["--offload-expert-chunk", str(a.offload_expert_chunk)] if a.offload_expert_chunk is not None else []) + (
                       ["--model-settings", a.model_settings] if a.model_settings else [])
                if a.budget_min is not None:
                    cmd += ["--budget-min", f"{a.budget_min - (time.time() - T0) / 60:.2f}"]
                with clock.phase("statistics"):
                    rc = subprocess.run(cmd, env=env).returncode
                if rc == 3:
                    log("budget reached while building the output statistics: rerun to resume")
                    sys.exit(3)
                if rc != 0:
                    raise SystemExit(f"output statistics failed (fitq.convert.hout_run exit {rc})")
            exp_opt = effective_moe_experts(a) == "onesided" and a.hout_experts is None
            hsrc = HoutSource(hdir, legacy=False,
                              expect=hout_expect(model_id, rows_text, a.hout_seed, a.hout_labels,
                                                 None, effective_hout_experts(a), a.hout_sums),
                              experts_optional=exp_opt)
            if role not in (RunRole.LEAD_RECORD, RunRole.WORKER, RunRole.SWAP_VERIFY):
                prior_read = (state.get("hout") or {}).get("files_read")
                hsrc.verify_available(
                    todo,
                    assembled_layers=assembled_layers,
                    prior_files_read=prior_read,
                    allow_pruned_assembled=bool(hout_internal and not a.hout_legacy),
                    need_mtp=need_mtp_hout,
                    mtp_assembled=mtp_assembled,
                )

    def hout_state():
        """the output statistics' record for the state and the file: this process's reads merged with those the state
        holds (an earlier job's, when resumed), so a resumed conversion records the same files_read as an uninterrupted
        one."""
        if hsrc is None:
            return dict(state["hout"]) if state.get("hout") else None
        hd = hsrc.describe()
        if state.get("hout"):
            hd["files_read"] = {**state["hout"].get("files_read", {}), **hd["files_read"]}
        return hd

    def _prune_internal_hout_layer(l_idx: int, *, last_of_layer: bool = True) -> None:
        prune_internal_hout_file(
            filename=f"layer{int(l_idx):03d}.pt",
            layer_key=str(int(l_idx)),
            layer_file=work / "layers" / f"L{int(l_idx):03d}.pt",
            state=state,
            work=work,
            folder=folder,
            model_dir=Path(a.model),
            hout_dir=hdir,
            hout_internal=hout_internal,
            hout_legacy=bool(a.hout_legacy),
            keep_work=bool(a.keep_work),
            partial=bool(partial),
            record_to=a.record_to,
            is_worker=(role in (RunRole.WORKER, RunRole.SWAP_VERIFY)),
            last_of_layer=last_of_layer,
        )

    def _prune_internal_hout_mtp() -> None:
        prune_internal_hout_file(
            filename="mtp.pt",
            layer_key="MTP",
            layer_file=work / "layers" / "MTP.pt",
            state=state,
            work=work,
            folder=folder,
            model_dir=Path(a.model),
            hout_dir=hdir,
            hout_internal=hout_internal,
            hout_legacy=bool(a.hout_legacy),
            keep_work=bool(a.keep_work),
            partial=bool(partial),
            record_to=a.record_to,
            is_worker=(role in (RunRole.WORKER, RunRole.SWAP_VERIFY)),
            last_of_layer=True,
        )

    # ---- the layer loop
    from fitq.format.container import Names as _HxNames, save_prepacked_source as _save_prepacked_source
    file_names_hdr = _HxNames.of(st.record_names())
    S = ids.shape[1]
    last_app = len(sched) - 1 if looped else max(todo)
    roots = stream_roots(a.stream_dirs, tdir)   # --stream-dirs: parity 0 / 1 on two drives (placement only)
    need_trunk = state["next"] <= last_app
    need_mtp_stream = bool(ends_too and arch.has_mtp and mtp_choice is not None
                           and not (work / "layers" / "MTP.pt").exists())
    need_head_stream = bool(ends_too and head_choice not in ("int8row", "exact") and not _head_is_done())
    need_streams = (need_trunk or need_mtp_stream or need_head_stream) and (not a.worker or a.capture_shards > 1)
    if need_streams:
        check_placement(tdir, roots)
        streams = {"base": Stream(roots, "base", base, arch.W, arch.dtype)}
        if pool.shape[0]:
            streams["pool"] = Stream(roots, "pool", pool, arch.W, arch.dtype)
        if up_on:   # the compressed model's hidden states of the base rows (fitq.convert.capture.UpstreamTap)
            streams["comp"] = Stream(roots, "comp", base, arch.W, arch.dtype)
        if a.mode == "streamed" and state["next"] > 0:
            if need_trunk:
                # Resuming inside decoder applications (including looped passes past max(todo))
                lost = [str(s.path(state["parity"])) for s in streams.values() if s.created[state["parity"]]]
                if lost:
                    raise SystemExit(
                        f"resuming at step {state['next']}: its input stream files {lost} did not exist (or had "
                        f"another size): the previous layer's rows are lost; give the run's own --transient / "
                        f"--stream-dirs, or convert again in a new work directory"
                    )
            elif ends_too:
                # Resuming past the last decoder layer into MTP / rotated HEAD still reads streams["base"] (and pool for MTP)
                req_streams = []
                if need_mtp_stream or need_head_stream:
                    req_streams.append(streams["base"])
                if need_mtp_stream and "pool" in streams:
                    req_streams.append(streams["pool"])
                lost = [str(s.path(state["parity"])) for s in req_streams if s.created[state["parity"]]]
                if lost:
                    raise SystemExit(
                        f"resuming into MTP/lm_head after layer {last_app}: its input stream files {lost} did not exist "
                        f"(or had another size): give the run's own --transient / --stream-dirs, or convert again in a new work directory"
                    )
    else:
        streams = {}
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
                   attn_plain8=a.attn == "plain8", sign_groups=a.sign_groups, moe_eps=a.moe_eps,
                   cover_N=a.moe_cover_n, expert_chunk=a.expert_chunk,
                   keep_orig=a.fingerprint or a.save_orig or (up_on and a.upstream_stages == "input"),
                   role_choice=role_choice, width_choice=width_choice, protect=prot,
                   expert_stats=a.expert_stats, experts_twosided=effective_moe_experts(a) == "twosided",
                   up_lambda=a.upstream_lambda, up_rho=a.upstream_rho,
                   up_ridge=a.upstream_ridge, moe_keep=(0 if explicit_role_exp_effort else mk), settings=st)
    from fitq.convert.quality import LayerQuality
    # the quality line follows the forward: opt-in (--layer-diag, --check-text, or --dense-only); off in a worker / recording
    layer_diag_on = bool(a.layer_diag or a.check_text is not None or a.dense_only)
    qual = LayerQuality(a.quality_rows if layer_diag_on and a.mode == "streamed" and not a.worker
                        and not (a.record_to or a.round_from)
                        else 0, a.quality_tokens,
                        a.quality_warn, log, work=work)
    if qual.on:   # the check rows, verified disjoint from the whole sample text (base + top-up candidates)
        from fitq.site import SiteError
        check_text = a.check_text
        if check_text is None:   # the site's default clean set (site.json texts.check), if the site names one
            try:
                check_text = site_value("texts", "check")
            except SiteError:
                pass
        qual.set_rows(check_text, ids, vocab=getattr(arch.tc, "vocab_size", None), explicit=a.check_text is not None)
    qual_held = lambda j: (work / "layers" / f"L{j:03d}.pt").exists()   # noqa: E731
    qual_recs = lambda j: torch.load(work / "layers" / f"L{j:03d}.pt", weights_only=False)["records"]   # noqa: E731

    # ---- --upstream-lambda / --upstream-rho (study option): the compressed model's stream of the base rows
    emb_q = {}

    def comp_input(l: int, par: int, rows: slice) -> torch.Tensor:
        """the compressed model's input of layer l for these base rows; layer 0: arch.embed (with the model's own
        expansion, e.g. qwen4x's hyper-connection streams) over the stored embedding's values (--embedding: int8 rows by
        default)."""
        sc = streams["comp"]
        if l > 0:
            return sc.h[par][rows].to(dev)
        if a.embedding_choice == "int8row" and getattr(arch, "model_type", None) == "qwen3_5":
            from fitq.format.tables import int8_rows

            # This architecture directly looks up rows. Int8 scales are per row,
            # so encoding only the current batch reconstructs the same values.
            raw = arch.embed(sc.ids[rows])
            _, reconstructed = int8_rows(st.embedding_name, raw.flatten(0, -2), need_record=False)
            return reconstructed.reshape(raw.shape).to(dev, raw.dtype)
        if "w" not in emb_q:   # once: the whole table as stored (per row, so equal to the file's rows)
            from fitq.format.tables import int8_rows, rows_values
            if a.embedding_choice == "int8row":
                _, R = int8_rows(st.embedding_name, arch.embed_w)
            elif a.embedding_choice == "exact":
                R = arch.embed_w
            else:
                R = rows_values(embedding_record())
            emb_q["w"] = R.to(arch.embed_w.device, arch.embed_w.dtype)
        w0, arch.embed_w = arch.embed_w, emb_q["w"]
        try:
            return arch.embed(sc.ids[rows]).to(dev)
        finally:
            arch.embed_w = w0

    @torch.no_grad()
    def upstream_capture(l: int, layer, hres: dict, par: int, layer_t=None, *, drop_base: bool = True) -> dict:
        """C, N per dense input of layer l (fitq.convert.capture.UpstreamTap): the ORIGINAL layer on x, on x~ the original
        layer (layer_t None) or layer_t (--upstream-stages input: the groups rounded so far decoded in).
        A3-A2: streams base and comp via RowReader (overlapping I/O + page-cache reuse; comp kept hot for comp_advance)."""
        tap, st_base = UpstreamTap(layer, hres["leader"], layer_t), streams["base"]
        run_t = None if layer_t is None else (lambda h: arch.run_layer(layer_t, l, h, st_base.ids[rows]))
        try:
            with arch.ple_cache([l], st_base.ids), contextlib.ExitStack() as rd:
                bit = (
                    iter(rd.enter_context(stream_reader(st_base, par, a.calib_bs, dev, drop=drop_base)))
                    if l > 0
                    else None
                )
                cit = (
                    iter(rd.enter_context(stream_reader(streams["comp"], par, a.calib_bs, dev, drop=False)))
                    if l > 0
                    else None
                )
                for i in range(0, st_base.N, a.calib_bs):
                    rows = slice(i, min(st_base.N, i + a.calib_bs))
                    x = next(bit)[2] if bit is not None else arch.embed(st_base.ids[rows])
                    xt = next(cit)[2] if cit is not None else comp_input(l, par, rows)
                    tap.pair(lambda h: arch.run_layer(layer, l, h, st_base.ids[rows]), x, xt, run_t)
        finally:
            tap.remove()
        return upstream_report(l, tap.result(), hres)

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
        recs = (torch.load(p, weights_only=False)["records"] if p.exists() else qual_recs(l))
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
        src = stream_reader(sc, par, a.calib_bs, dev, rows=(r0, r1)) if l > 0 else None
        with (stream_writer(sc, 1 - par, a.calib_bs, dev, rows=(r0, r1)) as out,
              (src or contextlib.nullcontext()), arch.ple_cache([l], sc.ids[r0:r1])):
            it = iter(src) if src is not None else None
            for i in range(r0, r1, a.calib_bs):
                rows = slice(i, min(r1, i + a.calib_bs))
                x = next(it)[2] if it is not None else comp_input(l, par, rows)
                out.put(i, arch.run_layer(layer, l, x, sc.ids[rows]))

    @torch.no_grad()
    def comp_advance(l: int, layer, par: int) -> None:
        """the compressed stream through layer l: its DENSE records' decoded weights (quality.apply_records: the
        readers' arithmetic) put into `layer` in place; routed experts stay original (so the lead never waits for card
        workers, and the stream is the same with or without them); a layer outside --layers: the original layer.
        With `--capture-shards K > 1`, splits the rows across all K GPUs (100% bit-identical to serial)."""
        if l in todo:
            _apply_layer_dense_records(l, layer)
        if shards:
            sharded_comp_advance(l, layer, par)
        else:
            comp_advance_rows(l, layer, par, (0, streams["comp"].N))
        if l == 0:
            emb_q.clear()   # free ~2.4 GB int8 embedding cache after Layer 0 (Layers 1..L-1 read comp stream)

    (work / "layers").mkdir(exist_ok=True)
    (work / "fp").mkdir(exist_ok=True)
    t_layer = []
    last = max(todo)

    def worker_active():
        """a registered --worker records that it claimed or saved work (the pipelined lead's rule, lead_may_claim)"""
        if registered:
            worker_beat(work, T0)

    class ChunkStore:
        """Parts of one step saved as they finish (<work>/layers/<name>.parts/<key>.pt: a decoder layer 'L###' =
        'dense' + one file per chunk of experts; the output layer 'HEAD' = one file per row chunk), so a step longer
        than one job resumes where it stopped (identical result: fitq.convert.layer, fitq.convert.ends)."""

        def __init__(self, name: str):
            self.dir = work / "layers" / f"{name}.parts"
            self.dir.mkdir(exist_ok=True)
            self.secs = []
            self.t = time.time()
            self.c0: dict | None = None

        def load(self, key):
            p = self.dir / f"{key}.pt"
            return torch.load(p, weights_only=False) if p.exists() else None

        def before(self):
            if a.budget_min and self.secs and (time.time() - T0 + max(self.secs)) / 60 > a.budget_min:
                log(f"budget: stopping inside a step before its part {len(self.secs) + 1} of this run (parts saved, "
                    f"rerun to resume)")
                sys.exit(3)
            self.t = time.time()
            self.c0 = dict(pmvit.COUNTS)

        def _write_part(self, key: str, obj, enc: dict) -> None:
            et = self.dir / f"{key}.enc.json.{os.getpid()}.tmp"   # per-process tmp names: never shared by two writers
            et.write_text(json.dumps(enc))
            os.replace(et, self.dir / f"{key}.enc.json")
            got = save_part(self.dir / f"{key}.pt", obj)
            if got == "conflict":
                log(f"  WARNING {self.dir.name}/{key}: saved first by another process with different bytes; the first "
                    f"copy stays ({key}.pt.conflict.json)")
            elif got == "same":
                log(f"  {self.dir.name}/{key}: saved first by another process, same bytes (this copy dropped)")

        def save(self, key, obj):
            # the encoder's sequences and truncation re-runs of this part (process-wide counter difference since
            # before(); parts are rounded one after another in a process): <key>.enc.json, written before the part
            c0 = self.c0 if self.c0 is not None else dict(pmvit.COUNTS)
            enc = {k: pmvit.COUNTS[k] - c0[k] for k in pmvit.COUNTS}
            self._write_part(key, obj, enc)
            self.secs.append(time.time() - self.t)
            self.c0 = None
            worker_active()

        def save_batch(self, items: list[tuple[str, object]]) -> None:
            """Save multiple sub-chunks rounded in one merged batch: attributes total encoder counts cleanly once and
            splits elapsed wall time per part so budget_min predictions are not inflated."""
            if not items:
                return
            c0 = self.c0 if self.c0 is not None else dict(pmvit.COUNTS)
            tot_enc = {k: pmvit.COUNTS[k] - c0[k] for k in pmvit.COUNTS}
            zero_enc = {k: 0 for k in pmvit.COUNTS}
            per_sec = (time.time() - self.t) / len(items)
            for idx, (key, obj) in enumerate(items):
                self._write_part(key, obj, tot_enc if idx == 0 else zero_enc)
                self.secs.append(per_sec)
            self.c0 = None
            worker_active()

    def embedding_record():
        """the embedding's record in --embedding's storage (exact: an ExactTensor); rows in a code are encoded once on
        the card and kept (<work>/layers/EMBED.parts/rows.pt), so the compressed stream and the file share them"""
        from fitq.format.records import ExactTensor
        from fitq.format.tables import int6_rows, int8_rows, packed_rows
        c, name = a.embedding_choice, st.embedding_name
        if c == "exact":
            return ExactTensor(name=name, tensor=arch.ck.get(name), role="embedding")
        if c in ("int8row", "int6row"):
            return (int8_rows if c == "int8row" else int6_rows)(name, arch.ck.get(name))[0]
        store = ChunkStore("EMBED")
        got = store.load("rows")
        if got is None:
            store.before()
            got, _ = packed_rows(name, arch.ck.get(name), role="embedding", device=dev, choice=c)
            store.save("rows", got)
        return got

    def enc_total(name: str) -> dict:
        """A step's encoder counts summed over its saved parts (<name>.parts/*.enc.json) -> layers/<name>.enc.json;
        parts saved by a tree without the counts are listed as 'parts_uncounted'."""
        d = work / "layers" / f"{name}.parts"
        cached = work / "layers" / f"{name}.enc.json"
        pts = sorted(d.glob("*.pt")) if d.exists() else []
        if not pts and cached.is_file():
            return json.loads(cached.read_text())
        tot = {k: 0 for k in pmvit.COUNTS} | {"parts_uncounted": 0}
        for p in pts:
            j = p.with_name(p.name[:-3] + ".enc.json")
            if j.exists():
                for k, v in json.loads(j.read_text()).items():
                    tot[k] = tot.get(k, 0) + v
            else:
                tot["parts_uncounted"] += 1
        atomic_write_json(cached, tot)
        frac = tot["trunc_reruns"] / tot["seqs"] if tot["seqs"] else 0.0
        log(f"{name}: encoder {tot['seqs']} sequences, {tot['trunc_reruns']} truncation re-runs ({100 * frac:.4f} %)"
            + (f", {tot['parts_uncounted']} parts uncounted" if tot["parts_uncounted"] else ""))
        return tot

    class SharedChunkStore(ChunkStore):
        """ChunkStore of a decoder layer whose routed experts are shared with card workers (--expert-workers on the
        lead, --worker on the others): a tap chunk of experts is rounded by the process that claims it
        (<parts>/t####.claim, created exclusively, {host, pid}); the lead waits for the parts of chunks others
        claimed; a claim whose process is no longer alive on this host is stale and taken over (the chunk is redone
        from its saved parts: same result, fitq.convert.layer.round_experts). --pipeline: the dense part is a task claimed
        the same way (<parts>/dense.claim, work_layer). Claims only coordinate: they stay after the part is saved."""

        def __init__(self, name: str, lead: bool, defer: bool = False):
            super().__init__(name)
            self.lead, self.defer = lead, defer
            self.gate = None   # --pipeline lead in work_layer: lead_may_claim, asked again before every claim

        def load(self, key):
            if self.lead:
                return super().load(key)
            # a worker never assembles the layer: a finished part is only marked as done
            return {"records": [], "stats": {}, "orig": {}} if (self.dir / f"{key}.pt").exists() else None

        def _owner(self, p: Path):
            return claim_owner(p)

        def claim(self, tag: str) -> bool:
            if self.gate is not None and not self.gate():
                return False
            got = claim_file(self.dir / f"{tag}.claim")
            if got:
                worker_active()
            return got

        def poll(self, tag: str, keys: list) -> tuple[str, list | None]:
            """Non-blocking status check for a deferred chunk: ('done', parts) | ('taken_over', None) | ('pending', None)."""
            if not self.lead:
                return ("done", [])
            done_paths = [self.dir / f"{k}.pt" for k in keys]
            st_t = task_status(self.dir / f"{tag}.claim", done_paths)
            if st_t == TaskStatus.DONE:
                return ("done", [super(SharedChunkStore, self).load(k) for k in keys])
            if st_t in (TaskStatus.OPEN, TaskStatus.CLAIMED_SELF, TaskStatus.STALE) and self.claim(tag):
                log(f"  {self.dir.name}: chunk {tag} taken over (its card worker stopped)")
                return ("taken_over", None)
            return ("pending", None)

        def wait_tick(self, tag: str, keys: list, poll_sec: float = 5.0, block: bool = False) -> None:
            """One wait tick when all deferred chunks are still actively claimed by live workers."""
            if not self.lead:
                return
            if self.defer and not block:
                raise Pending(self.dir.name)
            if a.budget_min and (time.time() - T0) / 60 > a.budget_min:
                log("budget: stopping while waiting for card workers (parts saved, rerun to resume)")
                sys.exit(3)
            time.sleep(poll_sec)

        def wait(self, tag: str, keys: list, poll_sec: float = 5.0, block: bool = False):
            """Lead: the parts of a chunk another process claimed, once they all exist; None when the claimer stopped
            and this process took the chunk over. Worker: [] at once (it does not assemble the layer)."""
            if not self.lead:
                return []
            while True:
                status, got = self.poll(tag, keys)
                if status == "done":
                    return got
                if status == "taken_over":
                    return None
                self.wait_tick(tag, keys, poll_sec=poll_sec, block=block)

    class Pending(Exception):
        """Expert chunks of a layer are still with card workers (the lead goes on with the next layer)."""

    def _load_dense_shard_inputs(dcap: Path, man: dict, task: dict) -> tuple[dict, dict | None]:
        """Load ONLY the H / up / H_out tensors needed by one dense shard task (host-RAM bounded)."""
        meta_h = man["hres_meta"]
        hres_sub = {
            "leader": dict(meta_h["leader"]),
            "n": dict(meta_h["n"]),
            "H": {},
        }
        if meta_h.get("n_tok") is not None:
            hres_sub["n_tok"] = meta_h["n_tok"]
        up_sub = {}
        for ld in task["leaders"]:
            ldata = torch.load(dcap / man["leader_files"][ld], map_location="cpu", weights_only=False)
            hres_sub["H"][ld] = ldata["H"]
            if ldata.get("up") is not None:
                up_sub[ld] = ldata["up"]
        if up_sub:
            hres_sub["up"] = up_sub
        hout_sub = None
        if task.get("hout_file"):
            hout_sub = torch.load(dcap / task["hout_file"], map_location="cpu", weights_only=False)
        return hres_sub, hout_sub

    def _post_dense_shards(layer, l: int, pfx: str, hres: dict, hd, c, store, *, only: set | None = None,
                           stage: int = 0) -> tuple[dict, dict, dict, Path, list]:
        """Plan and write per-leader / per-task dense shard inputs + atomic manifest for layer `l` stage `stage`."""
        from fitq.convert.layer import plan_dense_tasks

        plan = plan_dense_tasks(layer, l, pfx, f"L{l}", hres, hd or None, c, log, only=only, stage=stage)
        tasks = plan["tasks"]
        dcap = capd / f"L{l:03d}.dshards"
        dcap.mkdir(parents=True, exist_ok=True)
        todo_tasks = [t for t in tasks if not (store.dir / f"{t['tag']}.pt").exists()]
        leader_files: dict[str, str] = {}
        man_tasks: list[dict] = []
        if todo_tasks:
            needed_leaders = sorted({ld for t in todo_tasks for ld in t["leaders"]})
            for li, ld in enumerate(needed_leaders):
                lf = f"s{stage:02d}_leader_{li:04d}.pt"
                lp = dcap / lf
                if not lp.exists():
                    ltmp = dcap / f"{lf}.{os.getpid()}.tmp"
                    lobj = {"H": hres["H"][ld].cpu(),
                            "up": ({k: v.cpu() for k, v in hres["up"][ld].items()}
                                   if ("up" in hres and ld in hres["up"]) else None)}
                    torch.save(lobj, ltmp)
                    os.replace(ltmp, lp)
                leader_files[ld] = lf
            for t in tasks:
                hf = None
                if t["two"] and not (store.dir / f"{t['tag']}.pt").exists():
                    hf = f"{t['tag']}_hout.pt"
                    hp = dcap / hf
                    if not hp.exists():
                        htmp = dcap / f"{hf}.{os.getpid()}.tmp"
                        torch.save({n: hd[n].cpu() for n in t["names"] if hd and n in hd}, htmp)
                        os.replace(htmp, hp)
                man_tasks.append({
                    "tag": t["tag"],
                    "names": t["names"],
                    "leaders": t["leaders"],
                    "numel": t["numel"],
                    "hout_file": hf,
                })
            man = {
                "sig": sig,
                "layer": l,
                "stage": stage,
                "order": list(plan["order"]),
                "pstats_exact": plan["pstats_exact"],
                "hres_meta": {
                    "leader": dict(hres["leader"]),
                    "n": dict(hres["n"]),
                    "n_tok": hres.get("n_tok"),
                },
                "leader_files": leader_files,
                "tasks": man_tasks,
            }
            mp = dcap / f"manifest_{stage:02d}.json"
            mtmp = dcap / f"manifest_{stage:02d}.{os.getpid()}.tmp"
            mtmp.write_text(json.dumps(man))
            os.replace(mtmp, mp)
        else:
            man = {
                "sig": sig,
                "layer": l,
                "stage": stage,
                "order": list(plan["order"]),
                "pstats_exact": plan["pstats_exact"],
                "hres_meta": {"leader": dict(hres["leader"]), "n": dict(hres["n"]), "n_tok": hres.get("n_tok")},
                "leader_files": {},
                "tasks": [{"tag": t["tag"], "names": t["names"], "leaders": t["leaders"],
                           "numel": t["numel"], "hout_file": None} for t in tasks],
            }
            mp = dcap / f"manifest_{stage:02d}.json"
            if not mp.exists():
                mtmp = dcap / f"manifest_{stage:02d}.{os.getpid()}.tmp"
                mtmp.write_text(json.dumps(man))
                os.replace(mtmp, mp)
        return plan, man, leader_files, dcap, todo_tasks

    def _dense_stage_sharded(layer, l: int, pfx: str, hres: dict, hd, c, store, *, only: set | None = None,
                             stage: int = 0) -> tuple[list, dict, dict]:
        """Run one independent dense stage across lead + `--worker` GPUs (100% bit-exact vs 1-GPU)."""
        from fitq.convert.layer import assemble_dense_tasks, plan_dense_tasks

        plan = plan_dense_tasks(layer, l, pfx, f"L{l}", hres, hd or None, c, log, only=only, stage=stage)
        tasks = plan["tasks"]
        if not tasks:
            return [], dict(plan["pstats_exact"]), {}
        if store is None or getattr(store, "claim", None) is None or len(tasks) <= 1:
            if store is not None and len(tasks) == 1:
                tag = tasks[0]["tag"]
                saved = store.load(tag)
                if saved is None:
                    store.before()
                    r, s, o = round_dense(layer, l, pfx, f"L{l}", hres, hd or None,
                                          dataclasses.replace(c, signs_done=set()), log, only=set(tasks[0]["names"]))
                    saved = {"records": r, "stats": s, "orig": o}
                    store.save(tag, saved)
                return assemble_dense_tasks(plan["order"], [saved], pfx, c, plan["pstats_exact"])
            return round_dense(layer, l, pfx, f"L{l}", hres, hd or None, c, log, only=only)

        plan, man, leader_files, dcap, todo_tasks = _post_dense_shards(
            layer, l, pfx, hres, hd, c, store, only=only, stage=stage
        )
        man_tasks = man["tasks"]

        def _lead_shard_inputs(mt: dict) -> tuple[dict, dict | None]:
            hres_sub = {
                "leader": dict(hres["leader"]),
                "n": dict(hres["n"]),
                "H": {ld: hres["H"][ld] for ld in mt["leaders"]},
            }
            if "n_tok" in hres:
                hres_sub["n_tok"] = hres["n_tok"]
            if "up" in hres:
                up_sub = {ld: hres["up"][ld] for ld in mt["leaders"] if ld in hres["up"]}
                if up_sub:
                    hres_sub["up"] = up_sub
            hout_sub = ({n: hd[n] for n in mt["names"] if n in hd} if hd is not None else None)
            return hres_sub, hout_sub

        parts_by_tag: dict[str, dict] = {}
        deferred: list[dict] = []
        # Quiet logger for lead's protect-off duplicate line (already logged once in plan_dense_tasks)
        t_log = (lambda msg: None if msg.startswith("  would protect ") else log(msg))
        try:
            for mt in man["tasks"]:
                tag = mt["tag"]
                saved = store.load(tag)
                if saved is not None:
                    parts_by_tag[tag] = saved
                    continue
                if store.claim(tag) and store.load(tag) is None:
                    hres_sub, hout_sub = _lead_shard_inputs(mt)
                    store.before()
                    r, s, o = round_dense(layer, l, pfx, f"L{l}", hres_sub, hout_sub,
                                          dataclasses.replace(c, signs_done=set()), t_log, only=set(mt["names"]))
                    saved = {"records": r, "stats": s, "orig": o}
                    store.save(tag, saved)
                    parts_by_tag[tag] = saved
                    del hres_sub, hout_sub
                else:
                    deferred.append(mt)
            for mt in deferred:
                tag = mt["tag"]
                got_list = store.wait(tag, [tag], poll_sec=1.0, block=True)
                if got_list is None:
                    hres_sub, hout_sub = _lead_shard_inputs(mt)
                    store.before()
                    r, s, o = round_dense(layer, l, pfx, f"L{l}", hres_sub, hout_sub,
                                          dataclasses.replace(c, signs_done=set()), t_log, only=set(mt["names"]))
                    saved = {"records": r, "stats": s, "orig": o}
                    store.save(tag, saved)
                    parts_by_tag[tag] = saved
                    del hres_sub, hout_sub
                else:
                    parts_by_tag[tag] = got_list[0]
        finally:
            if todo_tasks:
                (dcap / f"manifest_{stage:02d}.json").unlink(missing_ok=True)
                for lf in leader_files.values():
                    (dcap / lf).unlink(missing_ok=True)
                for mt in man_tasks:
                    if mt.get("hout_file"):
                        (dcap / mt["hout_file"]).unlink(missing_ok=True)
        return assemble_dense_tasks(plan["order"], [parts_by_tag[t["tag"]] for t in tasks],
                                    pfx, c, plan["pstats_exact"])

    def dense_part(layer, l: int, hres: dict, hd, c, *, store=None) -> dict:
        """The dense linears of decoder layer l rounded: the part 'dense' (quantise_layer; --pipeline: a dense task in
        work_layer; dense `--expert-workers`: intra-layer linear sharding via `store`). hd: the layer's output statistics
        'dense' dict (or None), c: the LayerCtx (its signs_done decides which sign records the part holds)."""
        pfx = arch.layer_prefix(l)
        if not (up_on and a.upstream_stages == "input"):
            return dict(zip(("records", "stats", "orig"),
                            _dense_stage_sharded(layer, l, pfx, hres, hd or None, c, store, stage=0)))
        # --upstream-stages input: one input group (HessianHooks leader) at a time in call order; the 'xt' pass runs a
        # copy of the layer holding the groups rounded before it (decoded: round_dense's original-basis Q), so each
        # group's eta holds the earlier layers' AND this layer's earlier groups' error (GPTAQ / QEP granularity)
        import copy
        from fitq.convert.layer import role_of
        from fitq.convert.roles import OPTIONAL_ROLES, PACKED_ROLES
        ck_local = st.checkpoint_local if st is not None else (lambda n: n)
        out, par = {"records": [], "stats": {}, "orig": {}}, state["parity"]
        active_groups = []
        for k in dict.fromkeys(hres["leader"].values()):
            names = [n for n, ld in hres["leader"].items() if ld == k]
            if not any(
                (r := role_of(n, st, l)) in PACKED_ROLES
                or (r in OPTIONAL_ROLES and c.choice_of(r, f"{pfx}{ck_local(n)}") != "exact")
                for n in names
            ):
                continue   # exact tensors only (written from the checkpoint): original in both passes
            active_groups.append((k, names))
        lt = None
        fused_up = hres.get("up") or {}
        for g_idx, (k, names) in enumerate(active_groups):
            last_group = (g_idx == len(active_groups) - 1)
            if g_idx == 0 and k in fused_up:
                up = {k: fused_up[k]}   # A3-A2: group 0 fused during base capture (zero extra forwards)
            else:
                # A3-A2: group 0 has no rounded weights yet (lt is None -> layer_t=None, skips deepcopy)
                up = upstream_capture(l, layer, {**hres, "leader": {n: k for n in names}}, par,
                                      layer_t=lt, drop_base=last_group)
            r, s, o = _dense_stage_sharded(layer, l, pfx, dict(hres, up=up), hd or None, c, store,
                                           only=set(names), stage=g_idx)
            out["records"] += r
            out["stats"].update(s)
            out["orig"].update(o)
            if not last_group:
                if lt is None:
                    lt = copy.deepcopy(layer)
                for n, Q in o.items():
                    w = lt.get_submodule(n).weight
                    w.data.copy_(Q.to(w.device, w.dtype))
        if lt is not None:
            del lt
        return out

    def _commit_layer(name: str, records: list, stats: dict, orig, orig_experts, *,
                      use_prepacked: bool = True, layer_key: str | None = None) -> int:
        """Single unified commit tail for decoder layers, pipelined dense shards, and MTP: writes <name>.pt
        atomically, records encoder totals, drops heavy .parts/*.pt files, cleans non-recorded capture files,
        optionally saves orig/fingerprint, updates state['stats'] + state['layers'], and returns weight count."""
        layer_out_p = work / "layers" / f"{name}.pt"
        if use_prepacked:
            _save_prepacked_source(layer_out_p, records, stats=stats, names=file_names_hdr, write_sidecar=True)
        else:
            torch.save({"records": records, "stats": stats}, work / "layers" / f"{name}.pt.tmp")
            os.replace(work / "layers" / f"{name}.pt.tmp", layer_out_p)
        enc_total(name)
        _parts_d = work / "layers" / f"{name}.parts"
        if _parts_d.exists():
            for _pf in _parts_d.glob("*.pt"):
                _pf.unlink(missing_ok=True)
        if not a.round_from:
            (capd / f"{name}.calls.pt").unlink(missing_ok=True)
            drop_spill(capd, name)
            (capd / f"{name}.dense.pt").unlink(missing_ok=True)
            shutil.rmtree(capd / f"{name}.dshards", ignore_errors=True)
        if a.save_orig:
            (work / "orig").mkdir(exist_ok=True)
            torch.save({"dense": orig, "experts": orig_experts}, work / "orig" / f"{name}.pt")
        if a.fingerprint and name != "MTP":
            from fitq.convert.runtime.fingerprint import layer_fingerprint
            fp = layer_fingerprint(orig, orig_experts, arch.dtype)
            atomic_write_json(work / "fp" / f"{name}.json", fp, indent=1, sort_keys=True)
        state["stats"].update(stats)
        state.setdefault("layers", {})[layer_key or name] = LayerStatus.ASSEMBLED.value
        return sum(math.prod(r.shape) for r in records if isinstance(r, stored))

    def quantise_layer(l, layer, hres, calls, defer: bool = False, ex=None):
        """Rounds and saves layer l; returns the number of packed / plain weights it stored (0 when done in an earlier job),
        or None when defer and expert chunks are still with card workers (finish_layer assembles it later). layer None:
        the dense part and every expert part are saved already (ex: an object with the experts' shape only)."""
        if (work / "layers" / f"L{l:03d}.pt").exists():
            if not a.round_from:   # a recording is only read
                drop_spill(capd, f"L{l:03d}")   # --capture-spill (this or an earlier job): shards not needed
                shutil.rmtree(capd / f"L{l:03d}.dshards", ignore_errors=True)
            if hsrc is not None:   # its statistics were read by that job: recorded as read (meta.hout.files_read)
                hsrc.note(
                    l,
                    prior_files_read=(state.get("hout") or {}).get("files_read"),
                    allow_pruned=bool(hout_internal and not a.hout_legacy),
                )
            return 0   # done in an earlier job (in-memory chunk resumed mid-chunk)
        ex = arch.experts(layer) if layer is not None else ex
        hl = hsrc.layer(l) if hsrc is not None else {"dense": None, "experts": None}
        pfx = arch.layer_prefix(l)
        store = (SharedChunkStore(f"L{l:03d}", lead=True, defer=bool(defer and ex is not None)) if a.expert_workers
                 else ChunkStore(f"L{l:03d}"))
        got = store.load("dense")
        if got is None:
            if a.expert_workers and not arch.moe:
                got = dense_part(layer, l, hres, hl["dense"], ctx, store=store)
            else:
                store.before()
                got = dense_part(layer, l, hres, hl["dense"], ctx)
                store.save("dense", got)
        shared_dn_hout = (
            shared_down_hout_from_dense(hl["dense"], int(ex.gate_up_proj.shape[2]), st, l)
            if (ex is not None and not a.dense_only and hl["dense"] is not None)
            else None
        )
        hl["dense"] = None
        records, stats, orig = got["records"], got["stats"], got["orig"]
        ctx.signs_done.update(r.key for r in records if isinstance(r, SignVector))   # loaded part: no second record
        o2 = None
        if ex is not None and not a.dense_only:   # --dense-only: the routed experts stay original (no records)
            k_gu = f"L{l}.in.{st.experts_module}.gate_up"
            had = k_gu in ctx.signs_done
            try:
                r2, s2, o2 = round_experts(ex, l, pfx, f"L{l}", "", calls, hl["experts"], ctx, log,
                                           tap_chunk=a.tap_chunk, chunks=store,
                                           shared_down_hout=shared_dn_hout)
            except Pending:
                if not had:
                    ctx.signs_done.discard(k_gu)   # its sign record goes with the layer when it is assembled
                return None
            finally:
                del shared_dn_hout
            records += r2
            stats.update(s2)
        return _commit_layer(
            f"L{l:03d}", records, stats, orig, o2,
            use_prepacked=not (up_on or layer_diag_on),
            layer_key=str(l),
        )

    def finish_layer(l: int, block: bool) -> None:
        """A layer whose parts were left to card workers (deferred): assembled when every part exists (block:
        waits, takes over chunks of stopped workers, rounds them itself)."""
        if (work / "layers" / f"L{l:03d}.pt").exists():
            pending.remove(l)
            return
        parts = work / "layers" / f"L{l:03d}.parts"
        if not arch.moe:
            # --round-from on dense models: round directly from L###.dense.pt if no dshards manifest exists
            dcap = capd / f"L{l:03d}.dshards"
            mp = dcap / "manifest_00.json"
            if not mp.is_file() and (capd / f"L{l:03d}.dense.pt").is_file():
                if not block:
                    return
                hres = load_dense_task(capd / f"L{l:03d}.dense.pt")
                layer = arch.build_layer(l)
                with clock.phase("rounding"):
                    nw = quantise_layer(l, layer, hres, None)
                del layer
                gc.collect()
                pending.remove(l)
                clock.progress(layers_done(), nw)
                log(f"layer {l}: recorded dense task assembled")
                return
            # Dense --pipeline (up_on=False): assemble completed dense shards posted in L###.dshards/manifest_00.json
            from fitq.convert.layer import assemble_dense_tasks
            if not mp.is_file():
                if block:
                    raise SystemExit(f"layer {l}: no dense shard manifest ({mp}): cannot assemble pipelined dense layer")
                return
            man = json.loads(mp.read_text())
            tasks = man.get("tasks", [])
            tags = [t["tag"] for t in tasks]
            if not all((parts / f"{tg}.pt").exists() for tg in tags):
                if not block:
                    return
                store = SharedChunkStore(f"L{l:03d}", lead=True, defer=False)
                pfx = arch.layer_prefix(l)
                blk = None
                deferred_d = []
                try:
                    for mt in tasks:
                        tg = mt["tag"]
                        if (parts / f"{tg}.pt").exists():
                            continue
                        if store.claim(tg) and not (parts / f"{tg}.pt").exists():
                            hres_sub, hout_sub = _load_dense_shard_inputs(dcap, man, mt)
                            if blk is None:
                                blk = arch.build_layer(l)
                            with clock.phase("rounding"):
                                store.before()
                                r, s, o = round_dense(blk, l, pfx, f"L{l}", hres_sub, hout_sub,
                                                      dataclasses.replace(ctx, signs_done=set()), log,
                                                      only=set(mt["names"]))
                            store.save(tg, {"records": r, "stats": s, "orig": o})
                            del hres_sub, hout_sub, r, s, o
                        else:
                            deferred_d.append(mt)
                    for mt in deferred_d:
                        tg = mt["tag"]
                        got_list = store.wait(tg, [tg], poll_sec=1.0, block=True)
                        if got_list is None:
                            hres_sub, hout_sub = _load_dense_shard_inputs(dcap, man, mt)
                            if blk is None:
                                blk = arch.build_layer(l)
                            with clock.phase("rounding"):
                                store.before()
                                r, s, o = round_dense(blk, l, pfx, f"L{l}", hres_sub, hout_sub,
                                                      dataclasses.replace(ctx, signs_done=set()), log,
                                                      only=set(mt["names"]))
                            store.save(tg, {"records": r, "stats": s, "orig": o})
                            del hres_sub, hout_sub, r, s, o
                finally:
                    if blk is not None:
                        del blk
                        gc.collect()
                        if dev.startswith("cuda"):
                            torch.cuda.empty_cache()
            loaded = [torch.load(parts / f"{tg}.pt", weights_only=False) for tg in tags]
            records, stats, orig = assemble_dense_tasks(
                man["order"], loaded, arch.layer_prefix(l), ctx, man.get("pstats_exact")
            )
            nw = _commit_layer(
                f"L{l:03d}", records, stats, orig, None,
                use_prepacked=not (up_on or layer_diag_on),
                layer_key=str(l),
            )
            pending.remove(l)
            clock.progress(layers_done(), nw)
            log(f"layer {l}: dense shards assembled ({len(tags)} shards)")
            return
        E = st.value(arch.tc, "num_experts")
        keys = [f"e{e:04d}" for e in range(0, E, a.expert_chunk)]
        if all((parts / f"{k}.pt").exists() for k in keys + ["dense"]):
            # every part saved: only shapes are needed (round_experts loads the parts, no tap, no rounding)
            I = st.value(arch.tc, "expert_width")
            D = st.value(arch.tc, "hidden_size")
            I2 = I if st.arch.get("code_path") == "ergo" else I * 2
            ex = types.SimpleNamespace(
                gate_up_proj=torch.empty(E, I2, D, device="meta"),
                down_proj=torch.empty(E, D, I, device="meta"),
            )
            with clock.phase("rounding"):
                nw = quantise_layer(l, None, None, None, ex=ex)
        elif block:
            cp = capd / f"L{l:03d}.calls.pt"
            hres = None
            if not (parts / "dense.pt").exists():   # --pipeline / --round-from: dense task
                hres = load_dense_task(capd / f"L{l:03d}.dense.pt")
                if hres is None:
                    raise SystemExit(f"layer {l}: no dense part and no dense task ({capd}/L{l:03d}.dense.pt): "
                                     f"its input statistics are lost and cannot be recaptured from this work "
                                     f"directory (the layer's input stream is overwritten); convert again in a new "
                                     f"work directory")
            layer = arch.build_layer(l)
            ex_l = arch.experts(layer)
            calls_l = load_calls(cp) if ex_l is not None else None
            with clock.phase("rounding"):
                nw = quantise_layer(l, layer, hres, calls_l)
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
        return sum((work / "layers" / f"L{j:03d}.pt").exists() for j in todo)

    # looped layers: the earlier applications' input statistics and expert calls of a layer, kept in the work directory
    # (<work>/loop/L###.a###.pt, written before the state advances: a resumed job finds them) until its last application
    def loop_save(l: int, ai: int, hres: dict, calls) -> None:
        from fitq.convert.capture import SpilledCalls
        d = work / "loop"
        d.mkdir(exist_ok=True)
        p = d / f"L{l:03d}.a{ai:03d}.pt"
        if isinstance(calls, SpilledCalls):
            calls.flush()
            saved_calls = {"spilled_dir": str(calls.dir), "shards": list(calls.shards)}
        else:
            saved_calls = calls
        torch.save({"hres": hres, "calls": saved_calls}, p.with_name(p.name + ".tmp"))
        os.replace(p.with_name(p.name + ".tmp"), p)

    def loop_merge(l: int, ai: int, hres: dict, calls):
        """(statistics, expert calls) of layer l over all its applications: the saved earlier ones + application ai's
        (merge_results; the calls in application order; supports both in-memory lists and --capture-spill SpilledCalls)"""
        from fitq.convert.capture import SpilledCalls
        apps = [j for j, (m, _) in enumerate(sched) if m == l and j < ai]
        parts = [torch.load(work / "loop" / f"L{l:03d}.a{j:03d}.pt", weights_only=False) for j in apps]
        if calls is None:
            all_calls = None
        elif isinstance(calls, SpilledCalls):
            calls.flush()
            sh = []
            for p in parts:
                pc = p["calls"]
                p_dir = Path(pc["spilled_dir"])
                if p_dir.resolve() == Path(capd).resolve():
                    sh += [dict(e) for e in pc["shards"]]
                else:
                    sdir_name = p_dir.name
                    sh += [dict(e, file=f"{sdir_name}/{e['file']}") for e in pc["shards"]]
            c_dir = Path(calls.dir)
            if c_dir.resolve() == Path(capd).resolve():
                sh += [dict(e) for e in calls.shards]
            else:
                cur_name = c_dir.name
                sh += [dict(e, file=f"{cur_name}/{e['file']}") for e in calls.shards]
            all_calls = SpilledCalls(Path(capd), sh)
        else:
            all_calls = [c for p in parts for c in p["calls"]] + list(calls)
        merged = merge_results([p["hres"] for p in parts] + [hres])
        log(f"  layer {l}: statistics of applications {apps + [ai]} merged ({len(merged['leader'])} linears in "
            f"{len(merged['H'])} input groups" + (f", {len(all_calls)} expert calls)" if all_calls is not None else ")"))
        return merged, all_calls

    def loop_drop(l: int) -> None:
        for p in (work / "loop").glob(f"L{l:03d}.a*.pt"):
            p.unlink()

    # layers the lead captured (reached their last application) and left to card workers in an earlier job
    last_app_of = {l: max(j for j, (m, _) in enumerate(sched) if m == l) for l in todo}
    pending = [l for l in todo if a.expert_workers and last_app_of[l] < state["next"]
               and not (work / "layers" / f"L{l:03d}.pt").exists()]
    if role not in (RunRole.WORKER, RunRole.SWAP_VERIFY):
        # a layer (or MTP) assembled after the last state save (kill / budget exit in between): restore its stats
        mtp_pfx = st.drafting["prefix"] if (arch.has_mtp and st.drafting) else None
        got = restore_layer_stats(state, work / "layers", todo, st.prefix + "layers.", mtp_prefix=mtp_pfx)
        if got:
            log(f"layers {got}: stats restored from their layer files (assembled after the last state save)")
            save_state()
    if role == RunRole.LEAD_ROUND_FROM:   # nothing to forward: every --layers layer is open, rounded from the recording
        missing = [l for l in todo if f"L{l:03d}" not in man["layers"]]
        if missing:
            raise SystemExit(f"--round-from {capd}: layers {missing} are not in the recording "
                             f"(it holds {sorted(man['layers'])})")
        for l in todo:   # the coverage record of each layer, as its forward left it
            if man["layers"][f"L{l:03d}"].get("coverage") is not None:
                state["coverage"][str(l)] = man["layers"][f"L{l:03d}"]["coverage"]
        pending = [l for l in todo if not (work / "layers" / f"L{l:03d}.pt").exists()]
        state["next"] = last_app + 1
        state["phase"] = RunPhase.DRAIN_PENDING.value
        save_state()
        log(f"--round-from {capd}: layers {pending} open (recorded by converter {man['converter']})")

    _w_cache: dict = {"layer_idx": None, "layer": None}

    def _w_clear_layer() -> None:
        if _w_cache["layer"] is not None:
            _w_cache["layer"] = None
            _w_cache["layer_idx"] = None
            gc.collect()
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()

    def _w_get_layer(layer_idx: int):
        if _w_cache["layer_idx"] == layer_idx and _w_cache["layer"] is not None:
            return _w_cache["layer"]
        _w_clear_layer()
        blk_new = arch.build_layer(layer_idx)
        _w_cache["layer_idx"] = layer_idx
        _w_cache["layer"] = blk_new
        return blk_new

    def work_layer(name: str, who: str = "worker") -> bool:
        """The open work of one captured step, as a card worker does it (the worker loop; --pipeline: the lead on its
        oldest open layer): the dense task of a decoder layer (<transient>/capture/L###.dense.pt) if its part is not
        saved and this process claims it (dense.claim), then the unclaimed expert tap chunks. True when this process
        rounded something. Both are rounded with an empty signs_done: sign keys are per layer ('L<l>.in.*') and the
        serial lead has recorded none of layer l when it rounds its dense part, so a part holds the same sign records
        whatever this process rounded before (and the lead's own signs_done stays that of the serial lead)."""
        cap = capd
        l = -1 if name == "MTP" else int(name[1:])                   # 'L###' or 'MTP'
        if (work / "layers" / f"{name}.pt").exists():
            return False
        store = SharedChunkStore(name, lead=False)
        if who == "lead":   # the pipelined lead: each claim only while no live worker would take it (lead_may_claim)
            store.gate = lead_gate
        blk, hl, did = None, None, False
        if (l >= 0 and (cap / f"{name}.dense.pt").exists() and not (store.dir / "dense.pt").exists()
                and store.claim("dense") and not (store.dir / "dense.pt").exists()):
            hres = load_dense_task(cap / f"{name}.dense.pt")
            if hres is not None:                                      # else: the layer was assembled meanwhile
                t = time.time()
                blk = _w_get_layer(l) if a.worker else arch.build_layer(l)
                try:
                    hl = hsrc.layer(l) if hsrc is not None else {"dense": None, "experts": None}
                except InputError:
                    if (work / "layers" / f"{name}.pt").exists():
                        return did   # lead committed & pruned internal hout concurrently
                    raise
                with clock.phase("rounding"):
                    store.before()
                    dp = dense_part(blk, l, hres, hl["dense"], dataclasses.replace(ctx, signs_done=set()))
                task = dict(by=who, host=platform.node(), pid=os.getpid(), sec=round(time.time() - t, 1))
                tt = store.dir / f"dense.task.json.{os.getpid()}.tmp"
                tt.write_text(json.dumps(task))
                os.replace(tt, store.dir / "dense.task.json")
                store.save("dense", dp)
                log(f"{who}: {name} dense task {task['sec']:.0f}s")
                del hres
                did = True
        if arch.moe:
            E = st.value(arch.tc, "num_experts")
            taps = [f"t{c0:04d}" for c0 in range(0, E, a.tap_chunk)]
            keys_of = {t: [f"e{e:04d}" for e in range(int(t[1:]), min(E, int(t[1:]) + a.tap_chunk), a.expert_chunk)]
                       for t in taps}
            open_ = [t for t in taps if is_claimable(store.dir / f"{t}.claim", [store.dir / f"{k}.pt" for k in keys_of[t]])]
            calls = None
            if open_:
                try:
                    calls = load_calls(cap / f"{name}.calls.pt")   # a list, or the index of --capture-spill's shards
                except FileNotFoundError:
                    pass   # the layer finished meanwhile
            shared_dn_hout = None
            if calls is not None:
                try:
                    if l >= 0:
                        blk = blk if blk is not None else (_w_get_layer(l) if a.worker else arch.build_layer(l))
                        hl = hl or (hsrc.layer(l) if hsrc is not None else {"dense": None, "experts": None})
                        exb, hx = arch.experts(blk), hl["experts"]
                        shared_dn_hout = shared_down_hout_from_dense(
                            hl.get("dense"), int(exb.gate_up_proj.shape[2]), st, l
                        )
                        hl["dense"] = None
                        args = (l, arch.layer_prefix(l), f"L{l}", "",
                                dataclasses.replace(ctx, signs_done=set()))
                    else:
                        _w_clear_layer()
                        blk = arch.build_mtp()
                        hm_w = hsrc.mtp() if hsrc is not None else {"dense": None, "experts": None}
                        hx = hm_w["experts"]
                        exb = arch.experts(arch.mtp_layer(blk))
                        ml, kp = arch.mtp_records   # the drafting block's record layer and its decoder layer's module prefix
                        shared_dn_hout = shared_down_hout_from_dense(
                            hm_w.get("dense"), int(exb.gate_up_proj.shape[2]), st, ml, kp=kp
                        )
                        del hm_w
                        args = (ml, st.drafting["prefix"] + kp, "MTP", kp, _mtp_ctx(ctx, mtp_choice, a))
                except InputError:
                    if (work / "layers" / f"{name}.pt").exists():
                        calls = None   # lead committed & pruned internal hout concurrently
                    else:
                        raise
            if calls is not None:
                log(f"{who}: {name}, {len(open_)} open expert chunks")
                with clock.phase("rounding"):
                    round_experts(exb, *args[:4], calls, hx, args[4], log, tap_chunk=a.tap_chunk, chunks=store,
                                  shared_down_hout=shared_dn_hout)
                del exb, calls, shared_dn_hout
                did = True
        if blk is not None:
            if not (a.worker and l >= 0 and blk is _w_cache["layer"]):
                del blk, hl
                gc.collect()   # see the layer loop
                if dev.startswith("cuda"):
                    torch.cuda.empty_cache()
        return did

    def work_dense_shards(who: str = "worker", *, only_layer: int | None = None, gate=None) -> bool:
        """Card worker (or pipelined lead): claim and round open intra-layer dense shard tasks under `<capd>/L###.dshards/`."""
        if not capd.exists() or a.record_to:
            return False
        did = False
        for mp in sorted(capd.glob("L[0-9]*.dshards/manifest_*.json")):
            dcap = mp.parent
            try:
                man = json.loads(mp.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if man.get("sig") != sig:
                continue
            l = int(man["layer"])
            if only_layer is not None and l != only_layer:
                continue
            if l not in todo or (work / "layers" / f"L{l:03d}.pt").exists():
                continue
            store = SharedChunkStore(f"L{l:03d}", lead=False)
            if gate is not None:
                store.gate = gate
            open_tasks = [
                mt for mt in man.get("tasks", [])
                if is_claimable(store.dir / f"{mt['tag']}.claim", store.dir / f"{mt['tag']}.pt")
            ]
            if not open_tasks:
                continue
            blk = None
            pfx = arch.layer_prefix(l)
            try:
                for mt in open_tasks:
                    if not mp.is_file() or (work / "layers" / f"L{l:03d}.pt").exists():
                        break
                    tag = mt["tag"]
                    if (store.dir / f"{tag}.pt").exists():
                        continue
                    if not store.claim(tag) or (store.dir / f"{tag}.pt").exists():
                        continue
                    try:
                        hres_sub, hout_sub = _load_dense_shard_inputs(dcap, man, mt)
                    except FileNotFoundError:
                        break   # stage assembled meanwhile
                    if blk is None:
                        blk = _w_get_layer(l) if a.worker else arch.build_layer(l)
                    t0 = time.time()
                    with clock.phase("rounding"):
                        store.before()
                        r, s, o = round_dense(blk, l, pfx, f"L{l}", hres_sub, hout_sub,
                                              dataclasses.replace(ctx, signs_done=set()), log, only=set(mt["names"]))
                    store.save(tag, {"records": r, "stats": s, "orig": o})
                    log(f"{who}: L{l:03d} dense shard {tag} ({','.join(mt['names'])}) {time.time() - t0:.1f}s")
                    del hres_sub, hout_sub, r, s, o
                    did = True
            finally:
                if blk is not None and not (a.worker and blk is _w_cache["layer"]):
                    del blk
                    gc.collect()
                    if dev.startswith("cuda"):
                        torch.cuda.empty_cache()
        return did

    # ---- --capture-shards K > 1: a decoder layer's capture cut into K slices of rows (fitq.convert.runtime.capshard), taken by the
    # lead and the --worker processes; one capture per card at a time (a lock per card: conv02's second worker on the
    # lead's card never captures beside the lead)
    shards = a.capture_shards > 1
    shard_root = tdir / "capshard"
    _active_accum_dirs: set[Path] = set()

    def _cleanup_active_accums() -> None:
        # On abnormal exit with an active sharded capture, clean BOTH the /dev/shm accumulator AND its shard dir
        # so resume never sees stale reduced=True partials referencing a deleted accumulator.
        for _ad in list(_active_accum_dirs):
            capshard.cleanup_accum(_ad)
            shutil.rmtree(_ad, ignore_errors=True)
            _active_accum_dirs.discard(_ad)

    if shards and not a.worker:
        atexit.register(_cleanup_active_accums)

    def card_lock():
        """this process's card held for one capture slice: an open lock file (close = release), a null context off
        the cards, None while another process of the run captures on this card"""
        if not dev.startswith("cuda"):
            return contextlib.nullcontext()
        import fcntl
        shard_root.mkdir(parents=True, exist_ok=True)
        f = open(shard_root / f"card.{torch.cuda.get_device_properties(torch.device(dev)).uuid}.lock", "a")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.close()
            return None
        return f

    def coverage_file(l: int, per_call: list, ai: int | None = None) -> None:
        """the routed tokens per expert and base call (work directory only: coverage plan) and their log line; ai =
        the application of a looped layer (one file per application)"""
        per = torch.stack(per_call)
        (work / "coverage").mkdir(exist_ok=True)
        atomic_torch_save({"rows_per_call": a.calib_bs, "tokens_per_row": S, "counts": per},
                          work / "coverage" / (f"L{l:03d}.a{ai:03d}.pt" if ai is not None else f"L{l:03d}.pt"))
        n = per.sum(0)
        log(f"  layer {l}: base rows route {int(n.sum())} expert-tokens; per expert min {int(n.min())} "
            f"median {int(n.median())} max {int(n.max())}, {int((n == 0).sum())} experts without a token")

    @torch.no_grad()
    def capture_slice(l: int, layer, ex, plan: dict, j: int, who: str) -> None:
        """slice j of layer l's capture: its base rows (statistics hooks + optional fused UpstreamTap + recorder),
        then its pool rows (recorder with stop_at on this slice's own counts), through `layer` in the serial pass's
        batches, each output row written at its place in the next parity; fp64 Gram sums reduced in-place into one
        shared `/dev/shm` accumulator (1x storage, zero disk thrashing); partial saved last (fitq.convert.runtime.capshard)"""
        app_s = plan.get("app")
        ai_s = int(app_s) if app_s is not None else l
        app_kw_s = {"app": int(app_s)} if app_s is not None else {}
        t0, d, par, bs = time.time(), capshard.layer_dir(shard_root, l, app_s), plan["parity"], plan["calib_bs"]
        if ai_s > 0 and emb_q:
            emb_q.clear()
        hooks = HessianHooks(layer) if plan["stats"] else None
        with_up = bool(plan.get("up") and hooks is not None)
        utap = {}
        sp = spill_dir(capd, f"L{l:03d}") if plan["spill"] and ex is not None else None
        recd = ExpertRecorder(ex, inputs=plan["inputs"], spill=sp) if ex is not None else None
        clog = capshard.CallLog(recd)
        _ps = prof.start("capture.slice")
        slice_ids = [streams[nm].ids[plan[nm][j][0]:plan[nm][j][1]]
                     for nm in ("base", "pool") if plan[nm][j][0] < plan[nm][j][1]]
        try:
            with arch.ple_cache([l], *slice_ids):
                for name in ("base", "pool"):
                    r0, r1 = plan[name][j]
                    if name == "pool":   # the statistics and upstream tap see the base rows only; the recorder tops up
                        if "t" in utap:
                            utap["t"].remove()
                        if hooks is not None:
                            hooks.remove()
                        if recd is not None:
                            recd.stop_at = plan["stop_at"]
                    if r0 == r1:
                        continue
                    st = streams[name]
                    up_this = with_up and name == "base"
                    src = stream_reader(st, par, bs, dev, rows=(r0, r1)) if ai_s > 0 else None
                    csrc = (stream_reader(streams["comp"], par, bs, dev, rows=(r0, r1), drop=False)
                            if (up_this and ai_s > 0) else None)
                    with (stream_writer(st, 1 - par, bs, dev, rows=(r0, r1)) as out,
                          (src or contextlib.nullcontext()), (csrc or contextlib.nullcontext())):
                        it = iter(src) if src is not None else None
                        cit = iter(csrc) if csrc is not None else None
                        for i in range(r0, r1, bs):
                            rows = slice(i, min(r1, i + bs))
                            x, hx = (next(it)[2:] if it is not None else (arch.embed(st.ids[rows]), None))
                            if hooks is not None:
                                hooks.reset_call()
                            clog.before()
                            tap = utap.get("t")
                            if up_this and tap is not None:
                                tap.first()
                            y = arch.run_layer(layer, l, x, st.ids[rows], **app_kw_s)
                            if up_this:
                                fwd = lambda h: arch.run_layer(layer, l, h, st.ids[rows], **app_kw_s)   # noqa: E731
                                xt = next(cit)[2] if cit is not None else comp_input(l, par, rows)
                                hooks.on = False
                                if recd is not None:
                                    recd.on = False
                                try:
                                    if tap is None:
                                        tap = utap["t"] = UpstreamTap(layer, dict(hooks.leader))
                                        tap.pair(fwd, arch.embed(st.ids[rows]) if l == 0 else hx.to(dev), xt)
                                    else:
                                        tap.second(fwd, xt)
                                finally:
                                    hooks.on = True
                                    if recd is not None:
                                        recd.on = True
                            clog.after(name)
                            out.put(i, y)
        finally:
            if "t" in utap:
                utap["t"].remove()
            if hooks is not None:
                hooks.remove()
            if recd is not None:
                recd.remove()
                if sp is not None:
                    recd.calls.flush(raise_on_error=False)
            prof.stop(_ps)
        if sp is not None:   # raise any writer error now that forward completed cleanly
            recd.calls.flush()
        if capshard.read_plan(d) != plan:   # the lead gave this layer step up meanwhile: nothing saved
            if sp is not None:
                shutil.rmtree(sp, ignore_errors=True)
            log(f"{who}: L{l:03d} capture slice {j}: the plan changed meanwhile, dropped")
            return
        reduced = False
        if plan["stats"] and hooks is not None:
            try:
                reduced = capshard.reduce_slice_stats(d, plan, j, hooks, utap.get("t")) is not None
            except capshard.AccumCorruptError as e:
                capshard.mark_accum_corrupt(d, str(e))
                log(f"{who}: L{l:03d} capture slice {j}: shared accumulator corrupted by crashed worker ({e}); flagging reset")
                if who == "lead":
                    raise
                return
        # Re-check plan epoch immediately before save_partial so a stale epoch-0 worker cannot write into an epoch-1 reset
        if capshard.read_plan(d) != plan:
            if sp is not None:
                shutil.rmtree(sp, ignore_errors=True)
            log(f"{who}: L{l:03d} capture slice {j}: the plan epoch changed during reduction, dropped")
            return
        capshard.save_partial(d, j, capshard.partial(plan, j, hooks, recd, clog, sp, reduced=reduced, by=who,
                                                     host=platform.node(), pid=os.getpid(), sec=round(time.time() - t0, 1)))
        log(f"{who}: L{l:03d} capture slice {j}/{plan['k']}: base rows {plan['base'][j]}, pool rows "
            f"{plan['pool'][j]} ({len(clog.ntok['pool'])} of {clog.batches['pool']} pool calls recorded) in "
            f"{time.time() - t0:.0f}s")

    def take_slice(d: Path, plan: dict, run) -> bool:
        """one open slice of the plan in d claimed and run(j) on this process's card (lock held); False when no
        slice is open and unclaimed or the card is busy with another process's slice"""
        open_ = [j for j in range(plan["k"]) if is_claimable(d / f"s{j:03d}.claim", capshard.part_path(d, j))]
        if not open_:
            return False
        lk = card_lock()
        if lk is None:
            return False
        with lk:
            for j in open_:
                if claim_file(d / f"s{j:03d}.claim") and not capshard.part_path(d, j).exists():
                    worker_active()
                    run(j)
                    return True
        return False

    def prune_spill(l: int, used: set) -> None:
        """--record-to: layer l's shard directories in the recording that no saved partial names and whose writer is
        gone (capshard.prune_spill)"""
        capshard.prune_spill(capd, f"L{l:03d}", used, pid_alive)

    def sharded_capture(l: int, layer, ex, par: int, app: int | None = None):
        """layer l's capture over K slices: the plan written (or a resumed step's kept with its partials), slices taken
        here like a --worker takes them, the others' awaited (a dead claimer's slice taken over), then merged ->
        (hres, the merged recorder: calls, per_call, counts, ntok, stop_at, n_base, ntok_base) (fitq.convert.runtime.capshard)"""
        t0 = time.time()
        ai_cur = int(app) if app is not None else l
        for p in shard_root.glob("L[0-9]*") if shard_root.exists() else ():   # steps saved before a kill
            try:
                if ".a" in p.name:
                    p_ord = int(p.name.split(".a", 1)[1].split(".", 1)[0])
                else:
                    p_ord = int(p.name[1:].split(".", 1)[0])
            except ValueError:
                continue
            if p_ord < ai_cur:
                capshard.cleanup_accum(p)
                shutil.rmtree(p, ignore_errors=True)
        stop_at = (resolve_moe_cover_stop_at(a.moe_cover_n, a.coverage, ex.gate_up_proj.shape[2])
                   if ex is not None and "pool" in streams else None)
        want_up = bool(up_on and a.upstream_stages == "layer" and l in todo
                       and not (work / "layers" / f"L{l:03d}.pt").exists())
        d = capshard.layer_dir(shard_root, l, app)
        _active_accum_dirs.add(d)
        for attempt in range(2):
            plan = capshard.make_plan(l, par, a.capture_shards, a.calib_bs, streams["base"].N,
                                      streams["pool"].N if "pool" in streams else 0, l in todo, l in todo,
                                      bool(a.capture_spill and l in todo), stop_at, sig, up=want_up, app=app,
                                      epoch=attempt)
            kept = capshard.open_plan(d, plan)
            if a.record_to and l in todo:   # a re-recording: the layer's earlier shards go, but the kept partials' own
                prune_spill(l, capshard.spill_dirs_used(d, plan) if kept else set())
            done0 = [j for j in range(plan["k"]) if capshard.part_path(d, j).exists()]
            if done0:
                log(f"layer {l}: capture slices {done0} kept from an earlier job (same plan)")
            corrupt_err = None
            while not all(capshard.part_path(d, j).exists() for j in range(plan["k"])):
                if capshard.read_accum_state(d) == capshard.AccumState.CORRUPT:
                    corrupt_err = "lock-verified dirty matrix accumulator"
                    break
                try:
                    if take_slice(d, plan, lambda j: capture_slice(l, layer, ex, plan, j, "lead")):
                        continue
                except capshard.AccumCorruptError as e:
                    corrupt_err = str(e)
                    break
                if a.budget_min and (time.time() - T0) / 60 > a.budget_min:
                    capshard.cleanup_accum(d)
                    shutil.rmtree(d, ignore_errors=True)
                    _active_accum_dirs.discard(d)
                    log("budget: stopping while waiting for capture slices (rerun to resume)")
                    sys.exit(3)
                time.sleep(0.5)
            if corrupt_err is not None:
                if attempt == 0:
                    log(f"layer {l}: shared Gram accumulator corrupted ({corrupt_err}); resetting layer capture cleanly")
                    capshard.cleanup_accum(d)
                    shutil.rmtree(d, ignore_errors=True)
                    continue
                raise RuntimeError(f"layer {l}: shared Gram accumulator corrupted twice ({corrupt_err}); aborting")
            t1 = time.time()
            _ps = prof.start("capture.merge")
            try:
                parts = capshard.load_partials(d, plan, None)
                if plan["stats"]:
                    need_reduced = [
                        p for p in parts
                        if plan["base"][int(p["slice"])][1] > plan["base"][int(p["slice"])][0]
                    ]
                    if need_reduced and all(p.get("reduced") for p in need_reduced):
                        hres = capshard.finalize_accum(d, plan, dev)
                    elif any(p.get("reduced") for p in parts):
                        raise capshard.AccumCorruptError(
                            f"layer {l}: mixed reduced and unreduced non-empty capture partials"
                        )
                    else:
                        hsum = capshard.HessianSum()
                        for p in parts:
                            hsum.add(p)
                            p["H"] = None
                        hres = hsum.result(dev)
                        del hsum
                        capshard.cleanup_accum(d)
                else:
                    hres = None
                    capshard.cleanup_accum(d)
                _active_accum_dirs.discard(d)
                break
            except capshard.AccumCorruptError as e:
                prof.stop(_ps)
                if attempt == 0:
                    log(f"layer {l}: shared Gram accumulator error ({e}); resetting layer capture cleanly")
                    capshard.cleanup_accum(d)
                    shutil.rmtree(d, ignore_errors=True)
                    continue
                raise
        if hres is not None and "up" in hres:
            upstream_report(l, hres["up"], hres)
        recd = None
        if ex is not None:
            recd = capshard.merge_routing(parts, ex.gate_up_proj.shape[0], stop_at)
            calls = capshard.merge_calls(parts, recd.keep, capd)
            recd.calls = calls if calls is not None else []
            freed = capshard.drop_unkept(parts, recd.keep, capd)
            if a.record_to and l in todo:   # shard directories of slices whose claimer died: not in the recording
                prune_spill(l, {p["calls"]["dir"] for p in parts if p["calls"] is not None and "dir" in p["calls"]})
            rec_pool = sum(len(p["pool_per_call"]) for p in parts)
            log(f"  layer {l}: pool calls taken {sum(recd.keep)} (serial rule) of {rec_pool} recorded by the slices "
                f"of {sum(p['pool_calls'] for p in parts)}" + (f"; {freed / 1e9:.2f} GB of surplus shards deleted"
                                                               if freed else ""))
        prof.stop(_ps)
        by = {}
        for p in parts:
            by.setdefault(f"{p['by']}:{p['pid']}", []).append(f"{p['slice']}:{p['sec']:.0f}s")
        log(f"layer {l}: captured in {a.capture_shards} slices in {t1 - t0:.0f}s, merged in {time.time() - t1:.1f}s "
            f"({'; '.join(f'{k} {v}' for k, v in by.items())})")
        del parts
        return hres, recd

    @torch.no_grad()
    def comp_advance_slice(l: int, layer, cplan: dict, j: int, who: str) -> None:
        """Advance slice j of `streams['comp']` through `layer` (100% bit-identical to serial comp_advance)."""
        t0 = time.time()
        cd = capshard.comp_dir(shard_root, l)
        r0, r1 = cplan["rows"][j]
        _ps = prof.start("capture.comp_slice")
        try:
            comp_advance_rows(l, layer, cplan["parity"], (r0, r1))
        finally:
            prof.stop(_ps)
        if l == 0:
            emb_q.clear()
        if capshard.read_plan(cd) != cplan:
            return
        capshard.save_comp_done(cd, j, {"by": who, "host": platform.node(), "pid": os.getpid(),
                                        "slice": j, "sec": round(time.time() - t0, 1)})
        log(f"{who}: L{l:03d} comp_advance slice {j}/{cplan['k']}: rows {[r0, r1]} in {time.time() - t0:.1f}s")

    def take_comp_slice(cd: Path, cplan: dict, run) -> bool:
        """Claim and run one open `comp_advance` slice under `card_lock()`."""
        open_ = [j for j in range(cplan["k"]) if is_claimable(cd / f"s{j:03d}.claim", capshard.comp_done_path(cd, j))]
        if not open_:
            return False
        lk = card_lock()
        if lk is None:
            return False
        with lk:
            for j in open_:
                if claim_file(cd / f"s{j:03d}.claim") and not capshard.comp_done_path(cd, j).exists():
                    worker_active()
                    run(j)
                    return True
        return False

    def sharded_comp_advance(l: int, layer, par: int) -> None:
        """Advance `streams['comp']` across all K GPUs via disjoint row slices (100% bit-identical to serial)."""
        t0 = time.time()
        cplan = capshard.make_comp_plan(l, par, a.capture_shards, a.calib_bs, streams["comp"].N, l in todo, sig)
        cd = capshard.comp_dir(shard_root, l)
        capshard.open_plan(cd, cplan)
        while not all(capshard.comp_done_path(cd, j).exists() for j in range(cplan["k"])):
            if take_comp_slice(cd, cplan, lambda j: comp_advance_slice(l, layer, cplan, j, "lead")):
                continue
            if a.budget_min and (time.time() - T0) / 60 > a.budget_min:
                log("budget: stopping while waiting for comp_advance slices (rerun to resume)")
                sys.exit(3)
            time.sleep(0.5)
        log(f"layer {l}: comp_advance in {a.capture_shards} slices in {time.time() - t0:.1f}s")

    def capture_work(who: str = "worker") -> bool:
        """--capture-shards (--worker): take an open capture slice or comp_advance slice of this run (lowest layer,
        lowest slice first) on this process's card with its own build of the layer; True when this process did one"""
        if not shards or not shard_root.exists():
            return False
        for d in sorted(shard_root.glob("L[0-9]*")):
            plan = capshard.read_plan(d)
            if plan is None or plan.get("sig") != sig:
                continue
            fmt = plan.get("format")
            l = int(plan["layer"])
            box = {}
            if fmt == capshard.COMP_FORMAT:
                def run_c(j):
                    _w_clear_layer()
                    box["layer"] = arch.build_layer(l)
                    if plan.get("in_todo"):
                        _apply_layer_dense_records(l, box["layer"])
                    with clock.phase("capture"):
                        comp_advance_slice(l, box["layer"], plan, j, who)

                got = take_comp_slice(d, plan, run_c)
            elif fmt == capshard.FORMAT:
                def run_s(j):
                    lyr = _w_get_layer(l) if a.worker else arch.build_layer(l)
                    if not a.worker:
                        box["layer"] = lyr
                    with clock.phase("capture"):
                        capture_slice(l, lyr, arch.experts(lyr), plan, j, who)

                got = take_slice(d, plan, run_s)
            else:
                continue
            if box:
                del box["layer"]
                gc.collect()   # see the layer loop
                if dev.startswith("cuda"):
                    torch.cuda.empty_cache()
            if got:
                return True
        return False

    if a.worker and a.swap_verify is not None:   # the switch-over check on a scratch copy (tools swap_check.py)
        name = f"L{a.swap_verify:03d}"
        if not (tdir / "capture" / f"{name}.calls.pt").exists():
            raise SystemExit(f"--swap-verify {a.swap_verify}: no captured calls of {name} in {tdir}/capture (the layer "
                             f"is not open in this copy)")
        did = work_layer(name, who="swap-verify")
        log(f"swap-verify: {name} {'re-rounded' if did else 'NOTHING re-rounded (no part left missing)'}")
        return
    if a.worker:
        # card worker: the open work of every step the lead has captured (--capture-shards: capture slices first, the
        # lead waits for them; intra-layer dense shards & HEAD chunks; --pipeline dense tasks, unclaimed expert chunks),
        # until the lead's capture has passed the last layer and no layer / head is left. --record-to: capture slices
        # only (a recording is not rounded). Registered in <work>/workers since its start; an idle poll counts as active
        # once a minute
        from fitq.convert.ends import work_head_chunks
        idle0, beat_t = None, time.time()
        while True:
            if capture_work():
                idle0 = None
                continue
            if work_dense_shards():
                idle0 = None
                continue
            if (not a.record_to and head_choice not in ("int8row", "exact")
                    and (capd / "HEAD.dshards" / "manifest.json").is_file()):
                _w_clear_layer()
                if work_head_chunks(arch, ctx, a, head_choice, SharedChunkStore("HEAD", lead=False),
                                    capd / "HEAD.dshards", sig, log):
                    idle0 = None
                    continue
            cap = capd
            pend = sorted({p.name.split(".")[0] for g in ("*.calls.pt", "*.dense.pt") for p in cap.glob(g)}
                          if cap.exists() and not a.record_to else ())
            # only this run's steps (a recording, --round-from, holds every layer it recorded)
            pend = [n for n in pend if n == "MTP" or int(n[1:]) in todo]
            pend = [n for n in pend if not (work / "layers" / f"{n}.pt").exists()]
            did = False
            for name in pend:
                did = capture_work() or did   # a capture slice posted meanwhile goes first
                did = work_layer(name) or did
            if did:
                idle0 = None
                continue
            dshards_left = any(
                int(mp.parent.name[1:].split(".")[0]) in todo
                and not (work / "layers" / f"{mp.parent.name.split('.')[0]}.pt").exists()
                for mp in cap.glob("L[0-9]*.dshards/manifest_*.json")
            ) if cap.exists() and not a.record_to else False
            cur_state = json.loads(state_p.read_text())
            cur_phase = cur_state.get("phase")
            if cur_phase is not None:
                # Single source of truth: stay alive until lead explicitly enters WRITE/DONE/RECORDED/DENSE_CHECKED
                can_exit = (cur_phase in WORKER_EXIT_PHASES) and not pend and not dshards_left
            else:
                # Legacy state.json fallback (without explicit phase): keep BOTH dense and MoE workers alive for HEAD
                mtp_left = (ends_too and arch.has_mtp and mtp_choice is not None and not a.record_to
                            and not (work / "layers" / "MTP.pt").exists())
                head_left = (ends_too and head_choice not in ("int8row", "exact") and not a.record_to
                             and not (work / "layers" / "HEAD.done").exists())
                can_exit = (cur_state["next"] > last_app and not pend and not dshards_left
                            and not mtp_left and not head_left)
            if can_exit:
                _w_clear_layer()
                log(f"worker: no work left (phase={cur_phase})")
                return
            if a.budget_min and (time.time() - T0) / 60 > a.budget_min - 1:
                log("worker: budget reached while idle")
                sys.exit(3)
            idle0 = idle0 or time.time()
            if time.time() - beat_t > 60:   # polling for work counts as active (the lead's rule): once a minute
                worker_active()
                beat_t = time.time()
            if a.idle_exit_min is not None and (time.time() - idle0) / 60 > a.idle_exit_min:
                # no open chunk for that long (the lead is capturing): release the card; rerun when chunks exist
                log(f"worker: idle {a.idle_exit_min} min, card released (exit 3)")
                sys.exit(3)
            time.sleep(1 if (shards or not arch.moe) else 10)   # dense / capture-shard waits stay snappy (1s)

    deferred_to = set()   # open layers the lead left to live card workers (logged once each)
    claim_asked = []      # when the lead first found open work (its grace runs from then: lead_may_claim)

    def lead_gate() -> bool:
        """the pipelined lead's claim rule (lead_may_claim), asked before it takes any open work and before each claim"""
        now = time.time()
        if not claim_asked:
            claim_asked.append(now)
        return lead_may_claim(work, a.lead_claim_idle_min, T0, a.lead_claim_grace_min, now=now, since=claim_asked[0])

    def lead_work(j: int) -> bool:
        """--pipeline lead on its oldest open layer: a card worker's work (work_layer / work_dense_shards); a layer
        with neither its dense part nor its dense task/shards goes to finish_layer(block=True) (hard error there).
        The lead takes open work only when no live card worker started or claimed / saved work within
        --lead-claim-idle-min, nor (for --lead-claim-grace-min minutes after it first found open work) while no worker
        registered since its start."""
        name = f"L{j:03d}"
        if not arch.moe:
            if not ((capd / f"{name}.dshards" / "manifest_00.json").is_file()
                    or (work / "layers" / f"{name}.pt").exists()):
                finish_layer(j, block=True)
                return True
            if not lead_gate():
                if j not in deferred_to:
                    deferred_to.add(j)
                    n = len(live_workers(work, a.lead_claim_idle_min))
                    log(f"lead: {name}'s open work left to {n} live card workers (active within "
                        f"{a.lead_claim_idle_min:g} min)" + ("" if n else
                        f"; grace: no worker registered since this start, {a.lead_claim_grace_min:g} min"))
                return False
            return work_dense_shards(who="lead", only_layer=j, gate=lead_gate)
        if not ((work / "layers" / f"{name}.parts" / "dense.pt").exists()
                or (capd / f"{name}.dense.pt").exists() or (work / "layers" / f"{name}.pt").exists()):
            finish_layer(j, block=True)
            return True
        if not lead_gate():
            if j not in deferred_to:
                deferred_to.add(j)
                n = len(live_workers(work, a.lead_claim_idle_min))
                log(f"lead: {name}'s open work left to {n} live card workers (active within "
                    f"{a.lead_claim_idle_min:g} min)" + ("" if n else
                    f"; grace: no worker registered since this start, {a.lead_claim_grace_min:g} min"))
            return False
        return work_layer(name, who="lead")

    def lead_idle():
        if a.budget_min and (time.time() - T0) / 60 > a.budget_min:
            log("budget: stopping while waiting for card workers (parts saved, rerun to resume)")
            sys.exit(3)
        time.sleep(5)

    def lead_assemble(j: int):
        """--pipeline: finish_layer without waiting; an assembled layer's stats are saved at once (state next / parity
        unchanged: the open layers' capture is already counted in them), and so are the statistics files its assembly
        read (hout_state): a lead killed before its next layer step's save would otherwise lose them, and the resumed
        file's meta.hout.files_read would lack them."""
        finish_layer(j, block=False)
        if j not in pending:
            state["hout"] = hout_state()
            save_state()
            _prune_internal_hout_layer(j, last_of_layer=True)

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

    from concurrent.futures import ThreadPoolExecutor as _PfPool
    _pf_pool = _PfPool(max_workers=1, thread_name_prefix="fitq-prefetch") if a.mode == "streamed" else None
    if _pf_pool is not None:
        atexit.register(_pf_pool.shutdown, wait=False)
    _pf_item: tuple[int, object] | None = None
    if role not in (RunRole.WORKER, RunRole.SWAP_VERIFY):
        if state["next"] <= last_app:
            set_phase(RunPhase.TRUNK)
        atomic_write_json(work / "lead.ready", {"pid": os.getpid(), "sig": sig, "boot": state.get("lead_boot")})
    if qual.on:
        qual.start(arch, state["next"], dev)
    while state["next"] <= last_app:
        ai, par = state["next"], state["parity"]
        l = sched[ai][0] if looped else ai
        app_kw = {"app": ai} if looped else {}   # run_layer's application (looped code paths only)
        last_of_l = not looped or ai == max(j for j, (m, _) in enumerate(sched) if m == l)
        if a.budget_min and t_layer and (time.time() - T0) / 60 + max(t_layer) / 60 > a.budget_min:
            log(f"budget: stopping before layer {l} (state saved, rerun to resume)")
            sys.exit(3)
        t1 = time.time()
        if a.pipeline:   # K captured layers open: work on the oldest like a card worker until it is assembled
            pipeline_wait(pending, a.pipeline, lead_work, lead_assemble, lead_idle)
            if a.budget_min and t_layer and (time.time() - T0) / 60 + max(t_layer) / 60 > a.budget_min:
                log(f"budget: stopping before the capture of layer {l} (state saved, rerun to resume)")
                sys.exit(3)
        floor_wait(l)
        assembled_this_step: list[tuple[int, bool]] = []
        if a.mode == "inmemory":
            # a chunk of layers: one transformers text model, calibrated in one pass per batch (fitq.convert.inmemory);
            # the state advances per chunk (the chunk's inner hidden states are not stored)
            from fitq.convert.runtime.inmemory import build_chunk, calibrate_chunk
            b = min(last + 1, l + a.chunk_layers)
            with clock.phase("capture"):
                model = build_chunk(arch, l, b)
                res, out_par = calibrate_chunk(arch, model, l, streams, par, a.calib_bs, moe_cover=True,
                                               cover_n=a.moe_cover_n)
            for j in range(l, b):
                if res[j]["coverage"] is not None:
                    state["coverage"][str(j)] = res[j]["coverage"]
                if j in todo:
                    with clock.phase("rounding"):
                        nw = quantise_layer(j, model.layers[j - l], res[j]["hres"], res[j]["calls"])
                    assembled_this_step.append((j, True))
                    clock.progress(layers_done(), nw)
            del model, res
            state.update(next=b, parity=out_par)
            done = f"layers {l}-{b - 1} (in-memory chunk)"
        else:
            tc = time.time()
            raw_pref = None
            if _pf_item is not None and _pf_item[0] == l:
                raw_pref = _pf_item[1].result()
                _pf_item = None
            elif _pf_item is not None:
                _pf_item[1].cancel()
                _pf_item = None
            layer = arch.build_layer(l, raw=raw_pref)
            del raw_pref
            if _pf_pool is not None and ai + 1 <= last_app:
                nxt_l = sched[ai + 1][0] if looped else (ai + 1)
                _pf_item = (nxt_l, _pf_pool.submit(arch.read_layer, nxt_l, arch.read_pool))
            ex = arch.experts(layer)
            # a layer outside --layers is only forwarded (its output feeds the next layer): no input statistics and no
            # host copies of its experts' inputs, only their routing (the coverage record); the same hidden states
            # --capture-shards K > 1: the slices' processes make their own hooks and recorders (sharded_capture)
            hooks = HessianHooks(layer) if l in todo and not shards else None
            if a.record_to and l in todo and not shards:   # a re-recording (resumed job): the layer's earlier shards go
                drop_spill(capd, f"L{l:03d}")              # first (sharded: open_layer_plan)
            recd = (ExpertRecorder(ex, inputs=l in todo,   # --capture-spill: a captured layer's calls to shards
                                   spill=spill_dir(capd, f"L{l:03d}") if a.capture_spill and l in todo
                                   else None) if ex is not None and not shards else None)

            # the correction's 'x' pass is the base forward itself (UpstreamTap.first/second): per base batch the layer
            # runs on x (statistics, recorder, tap) and then on x~ (tap only); the same batches in the same order as a
            # separate pass, one forward of the original layer less per batch (same tensors: tests/test_upstream.py part 6).
            # A3-A2: also fuse group 0 (first leader) under --upstream-stages input and keep base in page cache (drop=False).
            fuse_up_mode = (
                a.upstream_stages
                if (up_on and a.upstream_stages in ("layer", "input") and hooks is not None
                    and not (work / "layers" / f"L{l:03d}.pt").exists())
                else None
            )
            fuse_up = fuse_up_mode is not None
            utap = {}

            def run(st: Stream, bs: int, with_up: bool = False):
                # host I/O beside the card's work (fitq.convert.runtime.streamio): the input rows read and copied to the card one
                # batch ahead, the output rows copied back and written by a thread; the same rows in the same order
                keep_base = (fuse_up_mode == "input" and st is streams["base"])
                with stream_writer(st, 1 - par, bs, dev) as out, contextlib.ExitStack() as rd:
                    it = (
                        iter(rd.enter_context(stream_reader(st, par, bs, dev, drop=not keep_base)))
                        if ai > 0
                        else None
                    )
                    cit = (
                        iter(rd.enter_context(stream_reader(streams["comp"], par, bs, dev, drop=False)))
                        if (with_up and ai > 0)
                        else None
                    )
                    for i in range(0, st.N, bs):
                        rows = slice(i, min(st.N, i + bs))
                        x, hx = (next(it)[2:] if it is not None else (arch.embed(st.ids[rows]), None))
                        if hooks is not None:
                            hooks.reset_call()
                        tap = utap.get("t")
                        with torch.no_grad():
                            if with_up and tap is not None:
                                tap.first()
                            y = arch.run_layer(layer, l, x, st.ids[rows], **app_kw)
                            if with_up:
                                fwd = lambda h: arch.run_layer(layer, l, h, st.ids[rows], **app_kw)   # noqa: E731
                                xt = next(cit)[2] if cit is not None else comp_input(l, par, rows)
                                hooks.on = False
                                if recd is not None:
                                    recd.on = False
                                try:
                                    if tap is None:   # first batch: the leader map exists only after its forward
                                        if fuse_up_mode == "input":
                                            k0 = next(iter(dict.fromkeys(hooks.leader.values())))
                                            tap_leaders = {k0: k0}
                                        else:
                                            tap_leaders = dict(hooks.leader)
                                        tap = utap["t"] = UpstreamTap(layer, tap_leaders)
                                        tap.pair(fwd, arch.embed(st.ids[rows]) if l == 0 else hx.to(dev), xt)
                                    else:
                                        tap.second(fwd, xt)
                                finally:
                                    hooks.on = True
                                    if recd is not None:
                                        recd.on = True
                        out.put(i, y)

            with clock.phase("capture"):
                if shards:   # --capture-shards: the K slices over this process and the --worker processes, merged
                    hres, recd = sharded_capture(l, layer, ex, par, app=(ai if looped else None))
                    if recd is not None:
                        coverage_file(l, recd.per_call, ai if looped else None)
                        if "pool" in streams:
                            key_cov = f"{l}.a{ai}" if looped else str(l)
                            state["coverage"][key_cov] = cover_summary(recd.n_base, recd.counts, recd.stop_at,
                                                                       recd.ntok_base, recd.ntok)
                    if qual.on:   # the check rows through the ORIGINAL layer (statistics hooks and recorder off)
                        qual.capture(arch, layer, l, l in todo and not qual_held(l), dev)
                else:
                    cap_ids = [streams["base"].ids]
                    if "pool" in streams:
                        cap_ids.append(streams["pool"].ids)
                    if qual.on and qual.ids is not None:
                        cap_ids.append(qual.ids)
                    with arch.ple_cache([l], *cap_ids):
                        _ps = prof.start("capture.base")   # FITQ_CONV_PROF (off: None)
                        run(streams["base"], a.calib_bs, with_up=fuse_up)
                        prof.stop(_ps)
                        if "t" in utap:   # before the pool rows and the check rows: their forwards are not the tap's
                            utap["t"].remove()
                        if recd is not None:   # routed tokens per expert and base batch (work directory: coverage plan)
                            coverage_file(l, recd.per_call, ai if looped else None)   # the recorder's counts per call
                        if hooks is not None:
                            hooks.remove()
                        if "pool" in streams:
                            if recd is not None:
                                n_base, ntok_base = recd.counts.clone(), recd.ntok
                                recd.stop_at = resolve_moe_cover_stop_at(a.moe_cover_n, a.coverage, ex.gate_up_proj.shape[2])
                            _ps = prof.start("capture.pool")
                            run(streams["pool"], a.calib_bs)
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
                        if qual.on:   # the check rows through the ORIGINAL layer (statistics hooks and recorder off)
                            qual.capture(arch, layer, l, l in todo and not qual_held(l), dev)
                    _ps = prof.start("capture.hessians")
                    hres = hooks.result() if hooks is not None else None
                    if hooks is not None:
                        hooks.H.clear()
                        hooks = None
                        if dev.startswith("cuda"):
                            torch.cuda.empty_cache()
                    prof.stop(_ps)
                if fuse_up and "t" in utap:
                    hres["up"] = upstream_report(l, utap.pop("t").result(), hres)
                if (a.record_to and l in todo and not looped and hres is not None
                        and not (work / "layers" / f"L{l:03d}.pt").exists()):
                    capd.mkdir(parents=True, exist_ok=True)
                    save_dense_task(capd / f"L{l:03d}.dense.pt", hres)
                if ((a.expert_workers or a.record_to) and recd is not None and l in todo and not looped
                        and not (work / "layers" / f"L{l:03d}.pt").exists()):
                    # the recorded expert calls of this layer for the card workers (hard disk; deleted when the layer
                    # is done): they round the tap chunks they claim while this process rounds the dense part.
                    # --record-to: the recording keeps them (and the dense task) for every later rounding
                    capd.mkdir(parents=True, exist_ok=True)
                    if a.pipeline and not a.record_to:   # the dense task: this layer's input statistics, for whichever
                        save_dense_task(capd / f"L{l:03d}.dense.pt", hres)   # process claims it
                    cp = capd / f"L{l:03d}.calls.pt"
                    _ps = prof.start("capture.save_calls")
                    if a.capture_spill:   # the calls file = the index of the shards written during the capture
                        recd.calls.write_index(cp)
                    else:
                        torch.save(recd.calls, cp.with_name(cp.name + ".tmp"))
                        os.replace(cp.with_name(cp.name + ".tmp"), cp)
                    prof.stop(_ps)
                    calls_max[0] = max(calls_max[0], sum(s["bytes"] for s in recd.calls.shards)
                                       if a.capture_spill else cp.stat().st_size)
            if l in todo and a.record_to:   # recorded, nothing rounded: the manifest names the layer last
                record_layer(capd, rec_inputs, converter_version(), f"L{l:03d}", dict(
                    coverage=state["coverage"].get(str(l)), calls=len(recd.calls) if recd is not None else 0,
                    calls_bytes=sum(s["bytes"] for s in recd.calls.shards) if recd is not None else 0,
                    **({"capture_shards": a.capture_shards} if shards else {}),   # fitq.convert.runtime.capshard (K > 1 only)
                    package=package_hashes(), time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
                clock.progress(layers_done(), 0)
                log(f"layer {l}: recorded in {time.time() - tc:.0f}s ({capd})")
            elif l in todo and a.pipeline and recd is not None and not (work / "layers" / f"L{l:03d}.pt").exists():
                pending.append(l)   # rounded by card workers and by this process's window (pipeline_wait)
                state.setdefault("layers", {})[str(l)] = LayerStatus.CAPTURED_PENDING.value
                clock.progress(layers_done(), 0)
                log(f"layer {l}: captured in {time.time() - tc:.0f}s, open layers {pending}")
            elif l in todo and a.pipeline and not arch.moe and not (work / "layers" / f"L{l:03d}.pt").exists():
                hl = hsrc.layer(l) if hsrc is not None else {"dense": None, "experts": None}
                _post_dense_shards(layer, l, arch.layer_prefix(l), hres, hl["dense"], ctx,
                                   SharedChunkStore(f"L{l:03d}", lead=True, defer=False), stage=0)
                del hl
                pending.append(l)   # rounded by card workers and by this process's window (pipeline_wait)
                state.setdefault("layers", {})[str(l)] = LayerStatus.CAPTURED_PENDING.value
                clock.progress(layers_done(), 0)
                log(f"layer {l}: captured in {time.time() - tc:.0f}s, open dense layers {pending}")
            elif l in todo and not last_of_l:   # looped: an earlier application of l: its statistics kept for the last
                loop_save(l, ai, hres, recd.calls if recd is not None else None)
                state.setdefault("layers", {})[str(l)] = LayerStatus.LOOP_PARTIAL.value
                clock.progress(layers_done(), 0)
                log(f"layer {l} application {ai}: captured in {time.time() - tc:.0f}s (rounded after its last)")
            elif l in todo:
                calls = recd.calls if recd is not None else None
                if looped:   # the sums over every application of l (the earlier ones from the work directory)
                    hres, calls = loop_merge(l, ai, hres, calls)
                    if (a.expert_workers and calls is not None
                            and not (work / "layers" / f"L{l:03d}.pt").exists()):
                        capd.mkdir(parents=True, exist_ok=True)
                        cp = capd / f"L{l:03d}.calls.pt"
                        _ps = prof.start("capture.save_calls")
                        if a.capture_spill:
                            calls.write_index(cp)
                        else:
                            torch.save(calls, cp.with_name(cp.name + ".tmp"))
                            os.replace(cp.with_name(cp.name + ".tmp"), cp)
                        prof.stop(_ps)
                        calls_max[0] = max(calls_max[0], sum(s["bytes"] for s in calls.shards)
                                           if a.capture_spill else cp.stat().st_size)
                with clock.phase("rounding"):
                    _ps = prof.start("lead.quantise_layer")
                    nw = quantise_layer(l, layer, hres, calls, defer=bool(a.expert_workers and not looped))
                    prof.stop(_ps)
                if nw is None:   # expert chunks still with card workers: assembled after a later layer
                    pending.append(l)
                    state.setdefault("layers", {})[str(l)] = LayerStatus.CAPTURED_PENDING.value
                    nw = 0
                else:
                    assembled_this_step.append((l, last_of_l))
                clock.progress(layers_done(), nw)
            _ps = prof.start("lead.assemble")
            for j in list(pending):
                if a.pipeline:
                    lead_assemble(j)
                else:
                    finish_layer(j, block=False)
                    if j not in pending:
                        assembled_this_step.append((j, True))
            prof.stop(_ps)
            if up_on:   # the compressed stream through this layer (decoded records; resumable: written before the state)
                with clock.phase("capture"):
                    _ps = prof.start("capture.comp_advance")
                    comp_advance(l, layer, par)
                    prof.stop(_ps)
            if qual.on:
                with clock.phase("other"):   # the quality line (its time is logged per layer)
                    qual.advance(arch, qual_held, qual_recs, dev, layer_of=lambda j: layer if j == l else None)
            del hooks, recd, layer, ex
            state.update(next=ai + 1, parity=1 - par)
            done = f"layer {l} application {ai}" if looped else f"layer {l}"
        # the patched forwards (experts, router, attention, taps: instance attributes holding bound methods of their
        # module) keep a dropped layer's modules in reference cycles, i.e. ~5 GB of Flash-Next weights per layer on
        # the card until a cyclic collection: collect at every layer boundary (hout on Flash-Next: CUDA OOM at layer 11)
        gc.collect()
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()
        state["hout"] = hout_state()
        save_state()
        for _pl, _pl_last in assembled_this_step:
            _prune_internal_hout_layer(_pl, last_of_layer=_pl_last)
        if shards:   # the layer step is saved: its slices' partials and comp_advance slices are not needed
            _ld = capshard.layer_dir(shard_root, l, ai if looped else None)
            capshard.cleanup_accum(_ld)
            shutil.rmtree(_ld, ignore_errors=True)
            shutil.rmtree(capshard.comp_dir(shard_root, l), ignore_errors=True)
        if looped and last_of_l:   # only after the state is past layer l's last application: a kill before this
            loop_drop(l)           # save reruns that application, and its merge needs the earlier ones' files
        t_layer.append(time.time() - t1)
        log(f"{done}: {t_layer[-1]:.0f}s")
        prof.dump(work / "prof" / f"lead_{os.getpid()}.json")

    if role == RunRole.LEAD_RECORD:   # every --layers layer recorded (recording.json); rounding is the --round-from runs' job
        set_phase(RunPhase.RECORDED)
        log(f"--record-to {capd}: layers {sorted(recording_manifest(capd)['layers'])} recorded")
        return
    if pending:
        set_phase(RunPhase.DRAIN_PENDING)
    if a.pipeline and pending:   # the capture is through: every open layer, oldest first, worked on and assembled here
        pipeline_wait(pending, 1, lead_work, lead_assemble, lead_idle)
        # the statistics files read: the serial lead has read every layer's by its last layer step (quantise_layer at
        # capture), this lead reads an open layer's only when it assembles it; merged with what the state holds (a job
        # that only drains has read only the open layers' files)
        state["hout"] = hout_state()
        save_state()
    for l in list(pending):   # the lead's capture is through: the last layers' expert parts are awaited here
        finish_layer(l, block=True)
        state["hout"] = hout_state()
        save_state()
        _prune_internal_hout_layer(l, last_of_layer=True)
    if qual.on:
        with clock.phase("other"):
            qual.advance(arch, qual_held, qual_recs, dev)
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
        ctx_m = _mtp_ctx(ctx, mtp_choice, a)
        m = arch.build_mtp()
        exm = arch.experts(arch.mtp_layer(m))
        ml, kp = arch.mtp_records   # record layer field (-1 for 'mtp.' names) and the module prefix of its layer
        hooks = HessianHooks(m)
        recd = (ExpertRecorder(exm, spill=spill_dir(tdir / "capture", "MTP") if a.capture_spill else None)
                if exm is not None else None)

        def run_m(st: Stream):
            for i in range(0, st.N, a.calib_bs):
                rows = slice(i, min(st.N, i + a.calib_bs))
                hooks.reset_call()
                with torch.no_grad():
                    arch.run_mtp(m, arch.mtp_input(st.h[par][rows].to(dev)), st.ids[rows].to(dev))

        with clock.phase("capture"):
            run_m(streams["base"])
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
        if a.expert_workers and exm is not None:   # the MTP block's expert calls for the card workers
            (tdir / "capture").mkdir(exist_ok=True)
            cp = tdir / "capture" / "MTP.calls.pt"
            if a.capture_spill:
                recd.calls.write_index(cp)
            else:
                torch.save(recd.calls, cp.with_name(cp.name + ".tmp"))
                os.replace(cp.with_name(cp.name + ".tmp"), cp)
        hm = hsrc.mtp() if hsrc is not None else {"dense": None, "experts": None}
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
                r2, s2, mo2 = round_experts(exm, ml, st.drafting["prefix"] + kp, "MTP", kp,
                                            recd.calls, hm["experts"],
                                            ctx_m, log, tap_chunk=a.tap_chunk, chunks=store_m,
                                            shared_down_hout=shared_dn_mtp)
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
        _prune_internal_hout_mtp()
        del m, exm, hooks, recd, records
        gc.collect()   # see the layer loop
        clear_workspaces()
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()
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
                                sig=sig)
            atomic_write_json(work / "layers" / "HEAD.done", {"sig": sig, "done": True})
            state["head_done"] = True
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
            work=work,
            tdir=tdir,
            capd=capd,
            folder=folder,
            model_dir=Path(a.model),
            streams=streams,
            hsrc=hsrc,
            hout_dir=hdir,
            hout_internal=hout_internal,
            round_from=getattr(a, "round_from", None),
            record_to=getattr(a, "record_to", None),
            keep_work=bool(a.keep_work),
            partial=bool(partial),
            log=log,
        )

    tbl_unique_leaf = encode_tables(arch, st, tables, a, dev, clock, ChunkStore, log) if ends_too else (
        len({k.split(".")[-2] for k in tables}) == len(tables)
    )
    if ends_too and tables:
        set_phase(RunPhase.WRITE)

    def _on_done() -> None:
        set_phase(RunPhase.DONE)

    assemble_and_write(
        a=a, arch=arch, st=st, tables=tables, tbl_unique_leaf=tbl_unique_leaf,
        work=work, tdir=tdir, capd=capd, folder=folder, out=out, todo=todo, partial=partial,
        ends_too=ends_too, par=par, streams=streams, ctx=ctx, choice=choice, rec=rec,
        role_choice=role_choice, width_choice=width_choice, mtp_choice=mtp_choice,
        head_choice=head_choice, prot=prot, state=state, sig=sig, model_id=model_id,
        text=text, cov=cov, model_sums=model_sums, trim=trim, precision=precision,
        hsrc=hsrc, qual=qual, clock=clock, dev=dev, t0=T0,
        chunk_store_cls=ChunkStore, shared_chunk_store_cls=SharedChunkStore,
        embedding_record=embedding_record, atomic_write_json=atomic_write_json, log=log,
        verify_prepacked=resumed,
        hout_dir=hdir,
        hout_internal=hout_internal,
        ends=ends,
        on_done=_on_done,
    )


if __name__ == "__main__":
    main()
