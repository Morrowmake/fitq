# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CLI entry point for ``fitq heal`` and ``fitq convert --heal`` stage wiring."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

from fitq.convert.runtime.subprocess_orch import parse_gpus as _orch_parse_gpus
from fitq.heal.engine import HealConfig, heal_checkpoint


def build_heal_stage_argv(
    orig_dir: Path | str,
    out_dir: Path | str,
    *,
    gpus: list[str] | None = None,
    device: str = "auto",
    text_dir: Path | str | None = None,
    guard_text_dir: Path | str | None = None,
    rollback_out: Path | str | None = None,
    work_dir: Path | str | None = None,
    trust_remote_code: bool = False,
) -> list[str]:
    """Build deterministic argv for the opt-in ``fitq convert --heal`` pipeline stage."""
    argv = [str(orig_dir), str(out_dir), "--in-place", "--report", str(Path(out_dir) / "heal_report.json")]
    if gpus and len(gpus) > 1:
        argv += ["--gpus", "auto"]
    elif device and device != "auto":
        argv += ["--device", str(device)]
    if text_dir is not None:
        argv += ["--text", str(text_dir)]
    if guard_text_dir is not None:
        argv += ["--guard-text", str(guard_text_dir)]
    if rollback_out is not None:
        argv += ["--rollback-out", str(rollback_out)]
    if work_dir is not None:
        argv += ["--work", str(Path(work_dir) / "heal_work")]
    if trust_remote_code:
        argv.append("--trust-remote-code")
    return argv


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq heal",
        description=(
            "Zero-byte (+0 B) FP32 row-scale (s_row) KL healing for FITQ 2.0 checkpoints (single or multi-GPU). "
            "Recommended when base KL >= 0.06 (Dense <= 3.5 bpw, MoE <= 2.75 bpw)."
        ),
    )
    p.add_argument("orig", help="Original unquantized Hugging Face model directory")
    p.add_argument("quant", help="Input FITQ 2.0-dev model directory (or .fitq file)")
    p.add_argument("--out", default=None, help="Output directory for healed FITQ 2.0 checkpoint (mutually exclusive with --in-place)")
    p.add_argument("--in-place", action="store_true", help="Atomically patch the input checkpoint in place after full verification")
    p.add_argument("--gpus", default="auto", metavar="auto|IDS", help="GPUs to use: auto (all visible GPUs) or comma-separated IDs (e.g. 0,1)")
    p.add_argument("--device", default="auto", help="Single-device override when --gpus is not multi-GPU (auto, cuda:0, cpu)")
    p.add_argument("--steps", type=int, default=60, help="Optimization steps (default: 60)")
    p.add_argument("--batch-rows", type=int, default=4, help="Global batch rows per step across all GPUs (default: 4)")
    p.add_argument("--lr", "--lr-max", dest="lr_max", type=float, default=6e-4, help="Peak AdamW learning rate (default: 6e-4)")
    p.add_argument("--lr-min", type=float, default=6e-5, help="Cosine floor learning rate (default: 6e-5)")
    p.add_argument("--warmup-steps", type=int, default=6, help="Linear warmup steps (default: 6)")
    p.add_argument("--weight-decay", type=float, default=2e-2, help="AdamW weight decay on s_row deltas (default: 2e-2)")
    p.add_argument("--loss", default="fwd_kl", choices=("fwd_kl", "mix70"), help="Distillation loss (default: fwd_kl)")
    p.add_argument("--calib", dest="text", default=None, help="Calibration text (.jsonl/.jsonl.gz/.txt or packed dir; default: bundled 7-domain pack)")
    p.add_argument("--text", dest="text", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    p.add_argument("--personalize", default=None, metavar="PATH", help="Personal sessions (.jsonl/.jsonl.gz or packed dir); automatically enables general guard validation and reversible rollback sidecar")
    p.add_argument("--val-text", default=None, help="Optional explicit held-out validation text (.jsonl/.jsonl.gz)")
    p.add_argument("--guard-calib", "--guard-text", dest="guard_text", default=None, help="Optional general safety-gate validation set (.jsonl/.jsonl.gz or packed dir)")
    p.add_argument("--guard-rows", type=int, default=28, help="Validation rows sampled from --guard-calib (default: 28)")
    p.add_argument("--guard-max-regress-pct", type=float, default=0.5, help="Max allowed general guard KL regression %% before rejecting a heal step (default: 0.5)")
    p.add_argument("--train-rows", type=int, default=256, help="Training rows sampled from --calib (default: 256)")
    p.add_argument("--val-rows", type=int, default=42, help="Validation rows held out for best-step & alpha selection (default: 42)")
    p.add_argument("--seq-len", type=int, default=2048, help="Sequence length for teacher cache & healing (default: 2048)")
    p.add_argument("--eval-every", type=int, default=20, help="Validation cadence in steps (default: 20)")
    p.add_argument("--early-stop-patience", type=int, default=0, help="Stop after N non-improving validations (0 = disabled)")
    p.add_argument("--micro-bs", type=int, default=None, help="Override per-GPU micro-batch rows (default: auto from free VRAM)")
    p.add_argument("--ckpt-every", type=int, default=None, help="Override layer checkpointing cadence: 0=none, 1=every layer, k=every k-th (default: auto)")
    p.add_argument("--logit-chunk", type=int, default=None, help="Override vocabulary KL token chunk size (default: auto)")
    p.add_argument("--eval-bs", type=int, default=None, help="Override validation batch rows (default: auto)")
    p.add_argument("--offload-q", action="store_true", default=None, help="Force pinned-CPU uint8 weight offload (auto-enabled on 24 GB GPUs)")
    p.add_argument("--no-offload-q", dest="offload_q", action="store_false", help="Force GPU-resident uint8 weights")
    p.add_argument("--exact-hilo", action="store_true", help="Use 3-GEMM BF16 hi/lo forward instead of fast 1-GEMM BF16 Tensor Core default")
    p.add_argument("--teacher-cache", default=None, help="Path to reuse/save BF16 teacher activation cache (.pt)")
    p.add_argument("--work", default=None, help="Scratch directory for splits and teacher cache")
    p.add_argument("--report", default=None, help="Optional JSON receipt output path")
    p.add_argument("--rollback-out", default=None, help="Save original FP32 s_row scales to a reversible safetensors sidecar before patching")
    p.add_argument("--revert", default=None, metavar="SIDECAR", help="Revert a healed checkpoint back to its exact original FP32 s_row scales using SIDECAR")
    p.add_argument("--controls", action="store_true", help="Run planted Controls A/B before training")
    p.add_argument("--seed", type=int, default=123, help="Random seed (default: 123)")
    p.add_argument("--trust-remote-code", action="store_true", help="Allow custom HF model/tokenizer code")
    p.add_argument("--dry-run", action="store_true", help="Validate arguments and print JSON plan without running")
    return p


def _resolve_gpus(gpus_arg: str | None, device_arg: str) -> list[str]:
    if device_arg == "cpu":
        return []
    if gpus_arg is None or not str(gpus_arg).strip():
        return []
    try:
        return _orch_parse_gpus(str(gpus_arg), error_cls=ValueError)
    except ValueError:
        return []


def _single_gpu_device(gpus: list[str], device_arg: str) -> str:
    if device_arg != "auto" or len(gpus) != 1:
        return device_arg
    gid = str(gpus[0])
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        toks = [t.strip() for t in cvd.split(",") if t.strip()]
        if gid in toks:
            return f"cuda:{toks.index(gid)}"
    if gid.isdigit():
        return f"cuda:{gid}"
    return "cuda:0"


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if a.revert:
        from fitq.heal.patcher import revert_srow_rollback_sidecar

        try:
            rec = revert_srow_rollback_sidecar(a.quant, a.revert)
        except Exception as exc:
            print(f"fitq heal --revert: FAILED: {exc}", file=sys.stderr)
            return 1
        print(
            f"[fitq heal REVERTED] {a.quant} restored from {a.revert} "
            f"(exact_sha256={rec.get('restored_exact_sha256')}, weights_sha256={str(rec.get('weights_sha256') or '')[:16]}...)",
            flush=True,
        )
        return 0
    if a.out is not None and a.in_place:
        print("fitq heal: pass either --out DIR or --in-place, not both", file=sys.stderr)
        return 2
    if a.out is None and not a.in_place and not a.dry_run:
        a.out = str(Path(a.quant).with_name(Path(a.quant).name + "-healed"))

    if a.personalize:
        if a.text is not None:
            print("fitq heal: pass either --personalize or --calib/--text, not both", file=sys.stderr)
            return 2
        a.text = a.personalize
        if a.guard_text is None:
            from fitq.text import ingest as text_ingest
            if text_ingest.DEFAULT_CALIB_PATH.is_file():
                a.guard_text = str(text_ingest.DEFAULT_CALIB_PATH)
        if a.rollback_out is None and not a.dry_run:
            target_base = Path(a.out) if a.out is not None else Path(a.quant)
            a.rollback_out = str(target_base / "pre_personal_heal_rollback.safetensors")

    if a.trust_remote_code:
        os.environ["FITQ_TRUST_REMOTE_CODE"] = "1"

    gpus = _resolve_gpus(a.gpus, a.device)
    cfg = HealConfig(
        steps=int(a.steps),
        batch_rows=int(a.batch_rows),
        lr_max=float(a.lr_max),
        lr_min=float(a.lr_min),
        warmup_steps=int(a.warmup_steps),
        weight_decay=float(a.weight_decay),
        loss_type=str(a.loss),
        seq_len=int(a.seq_len),
        train_rows=int(a.train_rows),
        val_rows=int(a.val_rows),
        eval_every=int(a.eval_every),
        early_stop_patience=int(a.early_stop_patience),
        seed=int(a.seed),
        exact_hilo=bool(a.exact_hilo),
        offload_q=a.offload_q,
        micro_bs=a.micro_bs,
        ckpt_every=a.ckpt_every,
        logit_chunk=a.logit_chunk,
        eval_bs=a.eval_bs,
        run_controls=bool(a.controls),
        trust_remote_code=bool(a.trust_remote_code),
        guard_rows=int(a.guard_rows),
        guard_max_regress_pct=float(a.guard_max_regress_pct),
    )

    if a.dry_run:
        plan: dict[str, Any] = {
            "command": "fitq heal",
            "orig": str(a.orig),
            "quant": str(a.quant),
            "out": str(a.out) if a.out is not None else None,
            "in_place": bool(a.in_place),
            "gpus": gpus,
            "device": str(a.device),
            "steps": cfg.steps,
            "batch_rows": cfg.batch_rows,
            "lr_max": cfg.lr_max,
            "loss_type": cfg.loss_type,
            "exact_hilo": cfg.exact_hilo,
        }
        print(json.dumps(plan, indent=2))
        return 0

    try:
        if a.rollback_out:
            from fitq.heal.patcher import save_srow_rollback_sidecar

            rb = save_srow_rollback_sidecar(a.quant, a.rollback_out)
            print(
                f"[fitq heal] Saved reversible rollback sidecar: {rb['sidecar_path']} "
                f"({rb['tensor_count']} tensors, {rb['sidecar_bytes'] / (1024 * 1024):.1f} MiB)",
                flush=True,
            )
        res = heal_checkpoint(
            a.orig,
            a.quant,
            out_dir=a.out,
            in_place=bool(a.in_place),
            text_path=a.text,
            val_path=a.val_text,
            guard_text_path=a.guard_text,
            teacher_cache_path=a.teacher_cache,
            work_dir=a.work,
            gpus=gpus if len(gpus) > 1 else None,
            device=_single_gpu_device(gpus, a.device),
            cfg=cfg,
        )
    except Exception as exc:
        print(f"fitq heal: FAILED: {exc}", file=sys.stderr)
        return 1

    doc = res.as_dict()
    if a.report:
        rp = Path(a.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    print(
        f"[fitq heal DONE] val_kl: {res.b0_val_kl:.5f} -> {res.best_val_kl:.5f} "
        f"({res.best_val_kl_delta_pct:+.2f}%, best_step={res.best_step}, alpha={res.best_alpha}) | "
        f"{res.n_gpus} GPU(s), {res.sec_per_step:.2f}s/step, train={res.train_elapsed_s:.1f}s, "
        f"total={res.total_elapsed_s:.1f}s, peak_vram={res.peak_vram_gib:.2f} GiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
