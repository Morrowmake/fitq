# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Multi-GPU / disk-bounded wave planning helpers for ``fitq.convert.hout``."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

from fitq.budget.memory import hout_scratch_per_row_bytes as _hout_scratch_per_row_bytes, stage_itemsize
from fitq.convert.runtime.subprocess_orch import compute_row_ranges


def build_hout_waves_plan(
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
    free_bytes_override: int | None = None,
    defer_disk_error: bool = False,
    offload_argv: list[str] | None = None,
    width_map: str | None = None,
    segment_arg: str | None = None,
    keep_work: bool = False,
    no_mtp: bool = False,
    per_layer_hout_bytes: int | None = None,
    hout_cmd_fn: Callable[..., list[str]],
    free_disk_bytes_fn: Callable[[Path], int | None],
    error_cls: type[Exception] = RuntimeError,
) -> dict[str, Any] | None:
    """Build disk-bounded sequential multi-wave ``hout`` plan when ``--row-chunk off`` exceeds free disk or N GPUs > 1."""
    n_rows_i = max(1, int(n_est_rows))
    n_waves, wave_spans, deferred_err = 1, [(0, n_rows_i)], None

    if hout_row_chunk == "off":
        per_row_b = _hout_scratch_per_row_bytes(
            n_apps=n_apps, seq_len=seq_len, hidden_size=hidden_size, hc_mult=hc_mult,
            is_looped=is_looped, has_history=has_history, carry_mult=carry_mult, segment=segment,
            itemsize=stage_itemsize("cuda" if gpus else stage_device),
        )
        free_b = free_disk_bytes_fn(work_dir) if free_bytes_override is None else int(free_bytes_override)
        if free_b is not None:
            if per_row_b > int(0.85 * free_b):
                msg = (
                    f"insufficient scratch disk for hout (--row-chunk off): even 1 row needs "
                    f"~{per_row_b / 1e9:.2f} GB, free disk at {work_dir} is {free_b / 1e9:.2f} GB"
                )
                if defer_disk_error:
                    deferred_err = msg
                else:
                    raise error_cls(msg)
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
                "argv": hout_cmd_fn(
                    model_dir, effective_text_dir, sdir, "cuda:0" if gid is not None else stage_device,
                    threads, hout_row_chunk, hout_rows, model_settings, offload_argv, extra,
                    width_map=width_map, segment=segment_arg, no_mtp=no_mtp,
                ),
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
            "width_map": width_map, "segment_arg": segment_arg, "keep_work": bool(keep_work), "no_mtp": bool(no_mtp), "per_layer_hout_bytes": per_layer_hout_bytes,
        },
    }
