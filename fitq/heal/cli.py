# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CLI entry point for ``fitq heal`` and ``fitq convert --heal`` stage wiring."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Any

from fitq.convert.runtime.subprocess_orch import parse_gpus as _orch_parse_gpus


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


class _HealArgumentParser(argparse.ArgumentParser):
    """Support ``--help-all`` for advanced healing flags."""

    def parse_args(self, args=None, namespace=None):
        raw = list(sys.argv[1:] if args is None else args)
        if "--help-all" in raw:
            parser(show_all=True).print_help()
            raise SystemExit(0)
        return super().parse_args(raw, namespace)


def parser(*, show_all: bool = False) -> argparse.ArgumentParser:
    H = (lambda text: text) if show_all else (lambda _text: argparse.SUPPRESS)
    p = _HealArgumentParser(
        prog="fitq heal",
        description=(
            "Zero-byte (+0 B) post-quantization accuracy healing for FITQ 2.0 checkpoints (single or multi-GPU)."
        ),
        epilog=(None if show_all else "Run 'fitq heal --help-all' for optimizer and memory tuning flags."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    g_core = p.add_argument_group("Everyday Options")
    g_core.add_argument("orig", help="Original unquantized Hugging Face model directory or repo ID (or FITQ checkpoint directory with --revert)")
    g_core.add_argument("quant", nargs="?", default=None, help="Input FITQ 2.0 model directory (optional with --revert)")
    g_core.add_argument("-o", "--out", default=None, help="Output directory for healed checkpoint (default: <quant>-healed)")
    g_core.add_argument("--in-place", action="store_true", help="Patch the input checkpoint in place after full verification")
    g_core.add_argument("--personalize", default=None, metavar="PATH", help="Personal sessions (.jsonl/.jsonl.gz or packed dir); auto-enables general guard and reversible rollback sidecar")
    g_core.add_argument("--calib", dest="text", default=None, metavar="FILE", help="Calibration text (.jsonl/.jsonl.gz/.txt or packed dir; default: bundled 7-domain pack)")
    p.add_argument("--text", dest="text", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    g_core.add_argument("--gpus", default=None, metavar="auto|IDS", help="GPUs to use: auto (default: all visible GPUs unless --device is set) or comma-separated IDs (e.g. 0,1)")
    g_core.add_argument("--revert", default=None, metavar="SIDECAR", help="Revert a healed checkpoint back to its original scales using its rollback sidecar")
    g_core.add_argument("--report", default=None, metavar="FILE", help="Optional JSON summary report path")
    g_core.add_argument("--dry-run", action="store_true", help="Validate arguments and print plan JSON without running")
    g_core.add_argument("--help-all", action="store_true", help=argparse.SUPPRESS)

    g_adv = p.add_argument_group("Advanced")
    g_adv.add_argument("--device", default="auto", help=H("Single-device override when not multi-GPU (auto, cuda:0, cpu)"))
    g_adv.add_argument("--steps", type=int, default=60, help=H("Optimization steps (default: 60)"))
    g_adv.add_argument("--batch-rows", type=int, default=4, help=H("Global batch rows per step across all GPUs (default: 4)"))
    g_adv.add_argument("--lr", "--lr-max", dest="lr_max", type=float, default=6e-4, help=H("Peak AdamW learning rate (default: 6e-4)"))
    g_adv.add_argument("--lr-min", type=float, default=6e-5, help=H("Cosine floor learning rate (default: 6e-5)"))
    g_adv.add_argument("--warmup-steps", type=int, default=6, help=H("Linear warmup steps (default: 6)"))
    g_adv.add_argument("--weight-decay", type=float, default=2e-2, help=H("AdamW weight decay on scale deltas (default: 2e-2)"))
    g_adv.add_argument("--val-data", default=None, help=H("Optional explicit held-out validation data (.jsonl/.jsonl.gz)"))
    g_adv.add_argument("--guard-calib", "--guard-text", dest="guard_text", default=None, help=H("Optional general safety-gate validation set (.jsonl/.jsonl.gz or packed dir)"))
    g_adv.add_argument("--guard-rows", type=int, default=28, help=H("Validation rows sampled from --guard-calib (default: 28)"))
    g_adv.add_argument("--guard-max-regress-pct", type=float, default=0.5, help=H("Max allowed general guard KL regression %% before rejecting a step (default: 0.5)"))
    g_adv.add_argument("--train-rows", type=int, default=256, help=H("Training rows sampled from --calib (default: 256)"))
    g_adv.add_argument("--val-rows", type=int, default=42, help=H("Validation rows held out for best-step selection (default: 42)"))
    g_adv.add_argument("--seq-len", type=int, default=2048, help=H("Sequence length for healing (default: 2048)"))
    g_adv.add_argument("--eval-every", type=int, default=20, help=H("Validation cadence in steps (default: 20)"))
    g_adv.add_argument("--early-stop-patience", type=int, default=0, help=H("Stop after N non-improving validations (0 = disabled)"))
    g_adv.add_argument(
        "--alpha",
        "--alpha-candidates",
        dest="alpha_candidates",
        default=None,
        help=H("Comma-separated scale damping alpha(s) in (0, 1], e.g. '0.75' or '0.75,0.5' (default: 1.0,0.75,0.5)"),
    )
    g_adv.add_argument(
        "--weight-mode",
        choices=("auto", "resident", "offload", "stream"),
        default="auto",
        help=H("Weight residency mode: auto (default), resident (GPU uint8), offload (CPU uint8), or stream (on-the-fly mmap decode)"),
    )
    g_adv.add_argument("--micro-bs", type=int, default=None, help=H("Override per-GPU micro-batch rows (default: auto from free VRAM)"))
    g_adv.add_argument("--ckpt-every", type=int, default=None, help=H("Override layer checkpointing cadence: 0=none, 1=every layer, k=every k-th (default: auto)"))
    g_adv.add_argument("--logit-chunk", type=int, default=None, help=H("Override vocabulary KL token chunk size (default: auto)"))
    g_adv.add_argument("--eval-bs", type=int, default=None, help=H("Override validation batch rows (default: auto)"))
    g_adv.add_argument("--teacher-cache", default=None, help=H("Path to reuse/save BF16 teacher activation cache (.pt)"))
    g_adv.add_argument("--work", default=None, help=H("Scratch directory for splits and teacher cache"))
    g_adv.add_argument("--rollback-out", default=None, help=H("Save original scales to a reversible safetensors sidecar before patching"))
    g_adv.add_argument("--seed", type=int, default=123, help=H("Random seed (default: 123)"))
    g_adv.add_argument("--rank", type=int, default=0, help=H("Multi-host TCP DP rank in [0, world-size) (default: 0)"))
    g_adv.add_argument(
        "--world-size",
        type=int,
        default=1,
        help=H(
            "Multi-host TCP DP world size (default: 1 = single host; in --weight-mode stream, "
            "FITQ_HEAL_LAYER_SYNC=1 targets shared NFS page cache, while FITQ_HEAL_LAYER_SYNC=0 avoids straggler barriers on local NVMe)"
        ),
    )
    g_adv.add_argument("--master-addr", default=None, help=H("Master host IP/hostname workers connect to in multi-host TCP DP (required when --world-size > 1)"))
    g_adv.add_argument("--bind-addr", default=None, help=H("Bind IP for rank 0 TCP listener in multi-host TCP DP (default: 0.0.0.0)"))
    g_adv.add_argument("--master-port", type=int, default=29500, help=H("Master TCP port for multi-host TCP DP (default: 29500)"))
    g_adv.add_argument("--connect-timeout", type=float, default=300.0, help=H("Seconds to wait for TCP peers during multi-host handshake (default: 300)"))
    g_adv.add_argument("--trust-remote-code", action="store_true", help=H("Allow custom HF model/tokenizer code"))
    p.add_argument("--controls", action="store_true", help=argparse.SUPPRESS)
    return p


def _resolve_gpus(gpus_arg: str | None, device_arg: str) -> list[str]:
    if gpus_arg is None:
        if device_arg != "auto":
            return []
        try:
            return _orch_parse_gpus("auto", error_cls=ValueError)
        except ValueError:
            return []
    s = str(gpus_arg).strip()
    if not s:
        raise ValueError("--gpus cannot be empty; pass 'auto' or comma-separated GPU IDs (e.g. 0,1)")
    if device_arg == "cpu":
        if s.lower() == "auto":
            return []
        raise ValueError(f"cannot combine --device cpu with --gpus {gpus_arg!r}")
    if s.lower() == "auto":
        try:
            return _orch_parse_gpus("auto", error_cls=ValueError)
        except ValueError:
            return []
    return _orch_parse_gpus(s, error_cls=ValueError)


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

        target_quant = a.quant if a.quant is not None else a.orig
        try:
            rec = revert_srow_rollback_sidecar(target_quant, a.revert)
        except Exception as exc:
            print(f"fitq heal --revert: FAILED: {exc}", file=sys.stderr)
            return 1
        print(
            f"[fitq heal REVERTED] {target_quant} restored from {a.revert} "
            f"(exact_sha256={rec.get('restored_exact_sha256')}, weights_sha256={str(rec.get('weights_sha256') or '')[:16]}...)",
            flush=True,
        )
        return 0
    if a.quant is None:
        print("fitq heal: the following argument is required: quant (usage: fitq heal ORIG QUANT [options])", file=sys.stderr)
        return 2
    if a.out is not None and a.in_place:
        print("fitq heal: pass either --out DIR or --in-place, not both", file=sys.stderr)
        return 2
    ws = int(a.world_size)
    rank = int(a.rank)
    if ws < 1:
        print(f"fitq heal: --world-size must be >= 1, got {ws}", file=sys.stderr)
        return 2
    if not (0 <= rank < ws):
        print(f"fitq heal: --rank {rank} out of range for --world-size {ws}", file=sys.stderr)
        return 2
    if ws > 1:
        if not a.master_addr:
            print("fitq heal: --master-addr is required when --world-size > 1", file=sys.stderr)
            return 2
        if not (1 <= int(a.master_port) <= 65535):
            print(f"fitq heal: invalid --master-port {a.master_port}", file=sys.stderr)
            return 2
        if not (math.isfinite(float(a.connect_timeout)) and float(a.connect_timeout) > 0.0):
            print(f"fitq heal: --connect-timeout must be finite and > 0, got {a.connect_timeout}", file=sys.stderr)
            return 2
    if a.out is None and not a.in_place and not a.dry_run and rank == 0:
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

    try:
        gpus = _resolve_gpus(a.gpus, a.device)
    except ValueError as exc:
        print(f"fitq heal: {exc}", file=sys.stderr)
        return 2
    if ws > 1 and len(gpus) > 1:
        print("fitq heal: multi-host TCP DP (--world-size > 1) runs 1 local device per rank; pass --device or a single --gpus ID", file=sys.stderr)
        return 2

    alpha_cands: tuple[float, ...] | None = None
    if a.alpha_candidates is not None:
        raw_parts = [s.strip() for s in str(a.alpha_candidates).split(",") if s.strip()]
        if not raw_parts:
            print("fitq heal: --alpha-candidates requires at least one float in (0, 1]", file=sys.stderr)
            return 2
        parsed_a: list[float] = []
        for tok in raw_parts:
            try:
                val_a = float(tok)
            except ValueError:
                print(f"fitq heal: invalid --alpha-candidates value {tok!r}", file=sys.stderr)
                return 2
            if not (0.0 < val_a <= 1.0):
                print(f"fitq heal: --alpha-candidates value {val_a} out of range (0, 1]", file=sys.stderr)
                return 2
            parsed_a.append(val_a)
        alpha_cands = tuple(parsed_a)

    if a.dry_run:
        dry_rollback = a.rollback_out
        if dry_rollback is None and a.personalize:
            target_base = Path(a.out) if a.out is not None else (
                Path(a.quant) if a.in_place else Path(a.quant).with_name(Path(a.quant).name + "-healed")
            )
            dry_rollback = str(target_base / "pre_personal_heal_rollback.safetensors")
        plan: dict[str, Any] = {
            "command": "fitq heal",
            "orig": str(a.orig),
            "quant": str(a.quant),
            "out": str(a.out) if a.out is not None else None,
            "in_place": bool(a.in_place),
            "gpus": gpus,
            "device": str(a.device),
            "weight_mode": str(a.weight_mode),
            "steps": int(a.steps),
            "batch_rows": int(a.batch_rows),
            "lr_max": float(a.lr_max),
            **({"alpha_candidates": list(alpha_cands)} if alpha_cands is not None else {}),
            **({"personalize": str(a.personalize)} if a.personalize else {}),
            **({"calib": str(a.text)} if a.text else {}),
            **({"guard_text": str(a.guard_text)} if a.guard_text else {}),
            **({"rollback_out": str(dry_rollback)} if dry_rollback else {}),
            **(
                {
                    "rank": rank,
                    "world_size": ws,
                    "master_addr": str(a.master_addr),
                    "bind_addr": str(a.bind_addr or "0.0.0.0"),
                    "master_port": int(a.master_port),
                }
                if ws > 1 else {}
            ),
        }
        print(json.dumps(plan, indent=2))
        return 0

    if not Path(a.quant).exists():
        print(f"fitq heal: quant checkpoint {a.quant!r} does not exist", file=sys.stderr)
        return 2

    from fitq.plan import PlanError, resolve_model_dir

    try:
        orig_dir = resolve_model_dir(a.orig)
    except PlanError as exc:
        print(f"fitq heal: {exc}", file=sys.stderr)
        return 2
    if not (orig_dir / "config.json").is_file():
        print(
            f"fitq heal: orig {a.orig!r} (resolved to {orig_dir}) is not a Hugging Face model directory "
            f"(missing config.json); pass a local model folder or a Hugging Face repo ID",
            file=sys.stderr,
        )
        return 2

    from fitq.heal.engine import HealConfig, heal_checkpoint

    cfg = HealConfig(
        steps=int(a.steps),
        batch_rows=int(a.batch_rows),
        lr_max=float(a.lr_max),
        lr_min=float(a.lr_min),
        warmup_steps=int(a.warmup_steps),
        weight_decay=float(a.weight_decay),
        seq_len=int(a.seq_len),
        train_rows=int(a.train_rows),
        val_rows=int(a.val_rows),
        eval_every=int(a.eval_every),
        early_stop_patience=int(a.early_stop_patience),
        **({"alpha_candidates": alpha_cands, "alpha_candidates_explicit": True} if alpha_cands is not None else {}),
        seed=int(a.seed),
        weight_mode=str(a.weight_mode),
        micro_bs=a.micro_bs,
        ckpt_every=a.ckpt_every,
        logit_chunk=a.logit_chunk,
        eval_bs=a.eval_bs,
        run_controls=bool(a.controls),
        trust_remote_code=bool(a.trust_remote_code),
        guard_rows=int(a.guard_rows),
        guard_max_regress_pct=float(a.guard_max_regress_pct),
    )

    rb_stage: Path | None = None
    rb_final: Path | None = None
    rb_info: dict[str, Any] | None = None
    try:
        if a.rollback_out and rank == 0:
            from fitq.heal.patcher import save_srow_rollback_sidecar

            rb_final = Path(a.rollback_out)
            stage_outside_out = False
            if not a.in_place and a.out is not None:
                out_res = Path(a.out).resolve()
                rb_res = rb_final.resolve()
                stage_outside_out = (rb_res == out_res) or (out_res in rb_res.parents)
            if stage_outside_out:
                if a.work is not None:
                    rb_stage = Path(a.work) / f".pre_heal_rollback_{os.getpid()}.safetensors.tmp"
                else:
                    rb_stage = Path(a.out).resolve().parent / f".{Path(a.out).name}.rollback_{os.getpid()}.safetensors.tmp"
                rb_info = save_srow_rollback_sidecar(a.quant, rb_stage)
            else:
                rb_info = save_srow_rollback_sidecar(a.quant, rb_final)
                print(
                    f"[fitq heal] Saved reversible rollback sidecar: {rb_info['sidecar_path']} "
                    f"({rb_info['tensor_count']} tensors, {rb_info['sidecar_bytes'] / (1024 * 1024):.1f} MiB)",
                    flush=True,
                )
        if ws > 1:
            from fitq.heal.multi_host import heal_checkpoint_multi_host

            res = heal_checkpoint_multi_host(
                orig_dir,
                a.quant,
                rank=rank,
                world_size=ws,
                master_addr=str(a.master_addr),
                master_port=int(a.master_port),
                bind_addr=a.bind_addr,
                out_dir=(a.out if rank == 0 else None),
                in_place=(bool(a.in_place) if rank == 0 else False),
                text_path=a.text,
                val_path=a.val_data,
                guard_text_path=a.guard_text,
                teacher_cache_path=a.teacher_cache,
                work_dir=a.work,
                device=_single_gpu_device(gpus, a.device),
                cfg=cfg,
                connect_timeout_s=float(a.connect_timeout),
            )
        else:
            res = heal_checkpoint(
                orig_dir,
                a.quant,
                out_dir=a.out,
                in_place=bool(a.in_place),
                text_path=a.text,
                val_path=a.val_data,
                guard_text_path=a.guard_text,
                teacher_cache_path=a.teacher_cache,
                work_dir=a.work,
                gpus=gpus if len(gpus) > 1 else None,
                device=_single_gpu_device(gpus, a.device),
                cfg=cfg,
            )
        if rb_stage is not None and rb_final is not None and rb_info is not None:
            rb_final.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.replace(rb_stage, rb_final)
            except OSError:
                shutil.move(str(rb_stage), str(rb_final))
            rb_stage = None
            print(
                f"[fitq heal] Saved reversible rollback sidecar: {rb_final} "
                f"({rb_info['tensor_count']} tensors, {rb_info['sidecar_bytes'] / (1024 * 1024):.1f} MiB)",
                flush=True,
            )
    except Exception as exc:
        if rb_stage is not None:
            rb_stage.unlink(missing_ok=True)
        print(f"fitq heal: FAILED: {exc}", file=sys.stderr)
        return 1

    doc = res.as_dict()
    if a.report and rank == 0:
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
