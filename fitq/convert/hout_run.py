# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Output statistics in their own process (called by fitq.convert.driver).

fitq.convert.hout.build needs deterministic GPU algorithms (torch.use_deterministic_algorithms and the cuBLAS workspace
setting CUBLAS_WORKSPACE_CONFIG=:4096:8, which must be set before CUDA starts; HoutBuild measured the SDPA backward to
be run-to-run nondeterministic otherwise). The conversion itself must keep the default cuBLAS settings (the reference
stores were made with them: A1). So convert runs the statistics here, in a child process with that environment.

    python -m fitq.convert.hout_run --model DIR --ids FILE.pt --text-json FILE.json --out DIR --work DIR --seed S
                              [--budget-min M]
exit 3 = budget reached (resumable), 0 = done.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    from fitq.convert.runner import maths_device, maths_dtype
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--model-settings", default=None, help="the model's settings file (default: matched by model_type)")
    p.add_argument("--ids", required=True)
    p.add_argument("--text-json", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--threads", type=int, default=6, help="torch/OpenMP CPU thread count (default: 6)")
    p.add_argument("--budget-min", type=float, default=None)
    p.add_argument("--device", default="cuda", type=maths_device)
    p.add_argument("--experts", default="off", choices=["off", "on", "loop", "grouped_seq"], help="fitq.convert.hout --experts")
    p.add_argument("--sums", default="ieee", choices=["ieee", "bf16", "split"], help="fitq.convert.hout --sums")
    p.add_argument("--row-chunk", default="auto", help="fitq.convert.hout --row-chunk (default: auto)")
    p.add_argument("--chunk-mem-gib", type=float, default=None)
    p.add_argument("--chunk-dir", default=None)
    p.add_argument("--mem-divisor", type=int, default=1)
    p.add_argument("--segment", default="auto", help="fitq.convert.hout --segment (default: auto)")
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"],
                   help="within-layer MoE expert CPU offload: auto (default) | always | never")
    p.add_argument("--offload-expert-chunk", type=int, default=None, metavar="N",
                   help="experts per GPU transfer chunk when --offload-experts is active")
    p.add_argument("--expert-source", default="auto", choices=["auto", "mmap", "copy"],
                   help="how offloaded routed experts are held in host RAM: auto (default — mmap on POSIX when supported) | mmap | copy")
    p.add_argument("--text-dir", default=None, help="optional calibration text directory for kl_mask.pt loading")
    p.add_argument("--kl-mask", default="auto", choices=["auto", "off"],
                   help="assistant-only Fisher mask: auto (default, load kl_mask.pt or infer) | off")
    p.add_argument("--width-map", default=None, metavar="FILE",
                   help="width-map JSON; skips H_out hooks on linears pinned to exact/plain8")
    p.add_argument("--no-mtp", action="store_true",
                   help="skip MTP/drafter H_out capture (when drafter is omitted or stored exact)")
    p.add_argument("--emit-hin", default="auto", choices=["auto", "on", "off"],
                   help="emit triu-packed dense H_in cache during forward pass: auto (dense models) | on | off")
    p.add_argument("--hin-out", default=None, metavar="DIR",
                   help="output directory for dense H_in cache (default: <out>/hin_cache)")
    from fitq.convert.hout_reduce import add_shared_reduce_args, emitter_from_args
    add_shared_reduce_args(p)
    a = p.parse_args()
    if a.threads < 1:
        sys.exit(f"hout_run: --threads must be >= 1, got {a.threads}")
    if a.offload_expert_chunk is not None and a.offload_expert_chunk < 1:
        sys.exit(f"hout_run: --offload-expert-chunk must be >= 1, got {a.offload_expert_chunk}")
    if a.experts == "on":
        a.experts = "loop"
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        sys.exit("hout_run: CUBLAS_WORKSPACE_CONFIG must be :4096:8 (set by fitq.convert.driver)")
    import torch

    from fitq.convert import hout
    from fitq.convert.families import load_arch
    from fitq.convert.driver import fp32_ieee
    torch.set_num_threads(a.threads)
    precision = fp32_ieee()
    arch = load_arch(
        a.model,
        a.device,
        maths_dtype(a.device),
        settings=a.model_settings,
        offload_experts=a.offload_experts,
        offload_expert_chunk=a.offload_expert_chunk,
        expert_source=a.expert_source,
    )
    # --experts off: no expert H_out capture in this run -> no expert tap/stats buffers to reserve in _plan_layer_offload.
    arch.expert_taps_alloc = (a.experts != "off")
    ids = torch.load(a.ids, map_location="cpu")
    text = json.loads(Path(a.text_json).read_text())
    from fitq.convert.sources import load_valid_mask
    kl_mask = None
    if a.kl_mask == "auto":
        kl_mask, _kl_src = hout._load_or_infer_kl_mask(a.text_dir, ids, model_dir=a.model)
    valid_mask = load_valid_mask(a.text_dir, ids, text) if a.text_dir is not None else None
    if valid_mask is not None and bool(valid_mask.all().item()):
        valid_mask = None
    domain_scales = None
    log = lambda m: print(m, flush=True)
    from fitq.convert.blockfp_prefetch import arch_has_blockfp, describe_blockfp_prefetch_status
    if arch_has_blockfp(arch):
        bfp_ok, bfp_reason = describe_blockfp_prefetch_status(arch, dev=getattr(arch, "dev", a.device))
        log(f"hout: block-FP async GPU prefetch {'active' if bfp_ok else f'fallback ({bfp_reason})'}")
    from fitq.convert.runtime.ux import reap_stale_fitq_shm, shm_signal_guard

    reap_stale_fitq_shm()
    chunk, cdir = hout.chunk_plan(a, arch, int(ids.shape[0]), int(ids.shape[1]), log)
    seg = hout.segment_plan(a, arch, chunk, int(ids.shape[0]), log)
    sr_emitter = emitter_from_args(a)
    from fitq.convert.hout_hin_cache import DenseHinEmitter, resolve_model_fingerprint, should_emit_hin
    hin_emitter = None
    if should_emit_hin(arch, mode=a.emit_hin, shared_reduce=sr_emitter):
        hin_dir = Path(a.hin_out) if a.hin_out is not None else (Path(a.out) / "hin_cache")
        hin_emitter = DenseHinEmitter(
            arch,
            ids,
            hin_dir,
            Path(a.work),
            model_id=resolve_model_fingerprint(arch, a.model),
            row_chunk=chunk,
            valid_mask=valid_mask,
            text_id=text.get("text_id") if isinstance(text, dict) else None,
            log=log,
        )
    try:
        with shm_signal_guard((cdir,) if (cdir is not None and cdir.name.startswith("fitq-")) else ()):
            if hin_emitter is not None:
                hin_emitter.install()
            hout.build(arch, ids, Path(a.out), seed=a.seed, text=text, work_dir=Path(a.work), budget_min=a.budget_min,
                       log=log, experts=a.experts, sums=a.sums,
                       row_chunk=chunk, chunk_dir=cdir, segment=seg, kl_mask=kl_mask, width_map=a.width_map,
                       valid_mask=valid_mask, domain_scales=domain_scales, shared_reduce=sr_emitter,
                       include_mtp=not bool(a.no_mtp))
            if hin_emitter is not None:
                hin_emitter.finalize()
    except hout.Budget:
        if hin_emitter is not None:
            hin_emitter.close()
        sys.exit(3)
    finally:
        if hin_emitter is not None:
            hin_emitter.close()
    if fp32_ieee(set_=False) != precision:
        sys.exit("hout_run: fp32 precision settings changed during the statistics build")


if __name__ == "__main__":
    main()
