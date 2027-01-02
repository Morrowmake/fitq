# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CLI parser, recipe defaults, option validation, and choice helpers for ``fitq.convert.driver``."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

import torch

from fitq import __version__ as fitq_version
from fitq.convert.runtime.compat import set_ieee_fp32
from fitq.format.codes import canonical_value
from fitq.format.hadamard import (
    DEFAULT_SHARDED_ROT_IN_MAX,
    resolve_rot_in_max,
    validate_rot_in_sharded_max,
)


# ----------------------------------------------------------------------------------------------------------------------
# options
# ----------------------------------------------------------------------------------------------------------------------
DEFAULTS = dict(effort=None, kernel="auto", seed=0, damp=0.01, damp_out=1.0, lazy=128, calib_bs=8,
                calib_n=None, moe_cover_cap=2.0, moe_cover_n=None, moe_eps=0.01, rot_in_max=None,
                rot_in_sharded_max=DEFAULT_SHARDED_ROT_IN_MAX, rot_out_max=128,
                rounding="twosided", onesided=None, hout_seed=0,
                vision="exact", moe_dense="onesided", mtp="packed4", head="plain8", table="exact",
                head_chunk=8192, expert_chunk=16, tap_chunk=64)
CODE_OPTS = ("mtp", "head", "table", "embedding")   # options whose value may be CODE[:EFFORT]: recorded with the new names
REFERENCE_OPTS = {"rounding": "onesided"}
# fixed constants (no command-line switch): head rows per LDLQ call and experts per lockstep rounding call (memory only;
# chunking does not change the result)
FIXED = ("head_chunk", "expert_chunk")
# recipe keys that only cut the work into pieces (memory, scheduling; the result is the same for any value): recorded,
# never a deviation from the decided recipe, never set by a model's recipe block. tap_chunk = experts per Hessian tap
# and per claim (--tap-chunk)
CHUNKING = FIXED + ("tap_chunk",)
MAX_BATCH_TOKENS = 32768   # max --calib-bs x row length per batch
HIGH_VRAM_AUTO_BS_BYTES = 48 << 30   # >= 48 GiB GPU threshold for dynamic calib_bs (8->16) & long_bs (1->2)
MOE_KEEP_DEFAULT = 512   # default routed-expert beam keep for fq3p5..fq6 in FITQ 2.0
MOE_KEEP_10 = MOE_KEEP_DEFAULT


class _ExplicitRotInMaxAction(argparse.Action):
    """Store ``--rot-in-max`` while recording that the caller passed it explicitly."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, "_rot_in_max_explicit", True)


def effective_rot_in_max(a) -> int | None:
    """Resolved --rot-in-max: 128 default on FITQ 2.0 (all-128x128), or explicit --rot-in-max (0 = uncapped) / --single-node opt-in."""
    try:
        return resolve_rot_in_max(
            getattr(a, "rot_in_max", DEFAULTS["rot_in_max"]),
            fitq_fmt=str(getattr(a, "format", "2.0")),
            single_node=bool(getattr(a, "single_node", False)),
            explicit=bool(getattr(a, "_rot_in_max_explicit", False)),
        )
    except ValueError as e:
        raise SystemExit(f"--rot-in-max: {e}") from None


def resolve_auto_calib_bs(
    a,
    seq_len: int,
    argv,
    *,
    st=None,
    total_vram_bytes: int | None = None,
    log_fn=None,
) -> int:
    """Auto-scale default ``calib_bs`` (8 -> 16) on ``>= 48 GiB`` GPUs when not explicitly overridden.

    Respects ``MAX_BATCH_TOKENS=32768``, explicit ``--calib-bs``, model recipe overrides, ``--round-from``,
    and ``FITQ_AUTO_CALIB_BS=0|off``. Uses deterministic total GPU VRAM so lead and workers always agree.
    """
    if os.environ.get("FITQ_AUTO_CALIB_BS", "1").strip().lower() in ("0", "off", "false", "no"):
        return int(a.calib_bs)
    if getattr(a, "round_from", None):
        return int(a.calib_bs)
    given = list(sys.argv[1:] if argv is None else argv)
    explicit = any(g == "--calib-bs" or g.startswith("--calib-bs=") for g in given)
    if explicit:
        return int(a.calib_bs)
    if st is not None and "calib_bs" in (getattr(st, "recipe", None) or {}):
        return int(a.calib_bs)
    if int(a.calib_bs) != int(DEFAULTS["calib_bs"]):
        return int(a.calib_bs)
    vram_b = total_vram_bytes
    if vram_b is None:
        from fitq.convert.families._common import cuda_total_vram_bytes
        vram_b = cuda_total_vram_bytes(getattr(a, "device", "cuda"))
    if vram_b is None or int(vram_b) < HIGH_VRAM_AUTO_BS_BYTES:
        return int(a.calib_bs)
    s_len = max(1, int(seq_len))
    max_by_tokens = max(1, MAX_BATCH_TOKENS // s_len)
    target = min(16, max_by_tokens)
    if target > int(a.calib_bs):
        old_bs = int(a.calib_bs)
        a.calib_bs = int(target)
        if log_fn is not None:
            log_fn(
                f"[calib-bs] auto-sized default --calib-bs {old_bs} -> {a.calib_bs} "
                f"(seq_len={s_len}, {a.calib_bs * s_len}/{MAX_BATCH_TOKENS} tokens/batch on "
                f"{int(vram_b) / (1 << 30):.1f} GiB GPU)"
            )
    return int(a.calib_bs)


def resolve_long_bs(
    long_seq_len: int,
    calib_bs: int,
    *,
    total_vram_bytes: int | None = None,
    device=None,
) -> int:
    """Resolve long-context calibration batch size (1 -> 2 on ``>= 48 GiB`` GPUs within ``MAX_BATCH_TOKENS``)."""
    s_long = max(1, int(long_seq_len))
    vram_b = total_vram_bytes
    if vram_b is None and device is not None:
        from fitq.convert.families._common import cuda_total_vram_bytes
        vram_b = cuda_total_vram_bytes(device)
    auto_on = os.environ.get("FITQ_AUTO_CALIB_BS", "1").strip().lower() not in ("0", "off", "false", "no")
    if auto_on and vram_b is not None and int(vram_b) >= HIGH_VRAM_AUTO_BS_BYTES:
        max_by_tok = max(1, MAX_BATCH_TOKENS // s_long)
        if s_long >= 8192:
            return max(1, min(2, max_by_tok, int(calib_bs)))
        return max(1, min(int(calib_bs), max_by_tok))
    return 1 if s_long >= 8192 else max(1, min(int(calib_bs), 8192 // s_long))


def effective_moe_keep(a) -> int:
    """Resolved --moe-keep for this run: explicit CLI value if given (>= 0; 0 = off), else 512."""
    v = getattr(a, "moe_keep", None)
    if v is not None:
        if v < 0:
            raise SystemExit(f"--moe-keep {v}: must be >= 0 (0 = off / full spec keep)")
        return int(v)
    return MOE_KEEP_DEFAULT


def effective_moe_experts(a) -> str:
    """Resolved --moe-experts: explicit CLI value if given, else 'onesided'."""
    v = getattr(a, "moe_experts", None)
    if v is not None:
        return v
    return "onesided"


def effective_hout_experts(a) -> str:
    """Resolved --hout-experts for building H_out: explicit CLI value if given, else 'off' when routed experts are
    one-sided (skips routed-expert H_out, ~5x faster/smaller), else 'loop'."""
    v = getattr(a, "hout_experts", None)
    if v is not None:
        return v
    return "off" if effective_moe_experts(a) == "onesided" else "loop"


def vision_records(name: str, tensor: torch.Tensor, mode: str, *, rots=None, starts: int = 1) -> list:
    """Store one vision-tower tensor according to ``--vision`` (``exact | int8 | plain8 | int8row | fq4..fq6``).

    Returns a list of 1 record (``[rec]``) or 2 records (``[SignVector, PackedTensor]`` for rotated trellis codes):
    - ``exact``: ``ExactTensor`` as shipped;
    - ``int8`` / ``plain8``: 16-aligned 2D ``.weight`` as unrotated ``Plain8Tensor`` (FP32 ``s_row``), others ``ExactTensor``;
    - ``int8row`` (legacy): 2D ``.weight`` as ``TableRowsTensor(kind='int8row')``, others ``ExactTensor``;
    - ``fq2..fq6``: 16-aligned 2D ``.weight`` as rotated ``PackedTensor`` (``H = I``, ``VISION.in.<mod>`` sign vector,
      FP32 ``s_row``, ``role='vision'``), 1D/conv/non-16-aligned as ``ExactTensor``."""
    from fitq.format.codes import ALL_CODES, CodeChoice
    from fitq.format.records import ExactTensor, PackedTensor, Plain8Tensor, SignVector
    m = "plain8" if mode == "int8" else mode
    if m == "exact" or not name.endswith(".weight") or tensor.ndim != 2:
        return [ExactTensor(name=name, tensor=tensor, role="vision")]
    if m == "int8row":
        from fitq.format.tables import int8_rows
        vrec, _ = int8_rows(name, tensor, role="vision")
        return [vrec]
    if m == "plain8":
        if tensor.shape[0] % 16 == 0 and tensor.shape[1] % 16 == 0:
            from fitq.convert.protect import check_recon_guard
            from fitq.format.tables import SCALE_FLOOR
            with torch.no_grad():
                Ef = tensor.float()
                s = Ef.abs().amax(1, keepdim=True) / 127.0
                s = torch.where(s == 0, torch.full_like(s, SCALE_FLOOR), s)
                if not bool((torch.isfinite(s) & (s > 0)).all()):
                    raise ValueError(f"{name}: non-finite or non-positive fp32 row scale")
                q = torch.round(Ef / s).clamp(-127, 127) + 0.0
                Qr = q * s
                wmse = float((Ef - Qr).pow(2).sum() / Ef.pow(2).sum().clamp_min(1e-30))
                trig, lim = check_recon_guard("plain8", wmse)
                if trig:
                    import sys as _sys
                    print(
                        f"  WARNING: recon_guard: {name} (plain8) wmse={wmse:.4%} > limit={lim:.2%} -> storing exact",
                        file=_sys.stderr, flush=True,
                    )
                    return [ExactTensor(name=name, tensor=tensor, role="vision")]
                u8 = (q + 128).to(torch.uint8).cpu()
                s_row = s.view(-1).to(torch.float32).cpu()
            return [Plain8Tensor(name=name, layer=-1, shape=tuple(tensor.shape), u8=u8, s_row=s_row,
                                 sign_in=None, rot_in=1, out_neg=None, rot_out=1, role="vision")]
        return [ExactTensor(name=name, tensor=tensor, role="vision")]
    code_name, _, eff = m.partition(":")
    if code_name in ALL_CODES:
        N, K = int(tensor.shape[0]), int(tensor.shape[1])
        if N % 16 != 0 or K % 16 != 0:
            return [ExactTensor(name=name, tensor=tensor, role="vision")]
        from fitq.convert.drafter import _encode_split_cpu
        from fitq.convert.protect import check_recon_guard
        from fitq.format.hadamard import DEFAULT_ROT_IN_MAX_20, Rotations
        if rots is None:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            rots = Rotations(0, dev, DEFAULT_ROT_IN_MAX_20, None)
        choice = CodeChoice(code_name, eff or None, None, "auto", snapshot="2.0", starts=starts)
        key = f"VISION.in.{name.removesuffix('.weight')}"
        U = rots.get(key, K)
        si_key = key if U.b > 1 else None
        sv = SignVector(key=key, neg=(U.signs < 0).cpu(), block=U.b) if U.b > 1 else None
        with torch.no_grad():
            Wr = U.fwd(tensor.to(rots.device).double()).float()
            q = choice.quantizer(name, fp32_scales=True)
            q.fit(Wr, None)
            q.fit_group(Wr, 0)
            if Wr.is_cuda:
                Qr = q.quantize(Wr, 0)
                st = q.last_states
            else:
                if getattr(choice, "starts", 1) != 1:
                    raise ValueError(f"--vision {mode}: CPU encoding supports --starts 1 only")
                st = _encode_split_cpu(choice.pm, q._tiles(Wr / q.s))
                Qr = q._untile(choice.pm.decode(st).to(Wr.dtype), N, K) * q.s
            wmse = float((Wr - Qr).pow(2).sum() / Wr.pow(2).sum().clamp_min(1e-30))
            trig, lim = check_recon_guard(code_name, wmse)
            if trig:
                import sys as _sys
                print(
                    f"  WARNING: recon_guard: {name} ({code_name}) wmse={wmse:.4%} > limit={lim:.2%} -> storing exact",
                    file=_sys.stderr, flush=True,
                )
                return [ExactTensor(name=name, tensor=tensor, role="vision")]
            states = st.reshape(N // 16, K // 16, choice.nsteps).to(torch.int64).cpu()
            s_row = q.s.view(-1).to(torch.float32).cpu()
        rec = PackedTensor(
            name=name, layer=-1, shape=(N, K), code=choice.describe(), states=states, s_row=s_row,
            sign_in=si_key, rot_in=U.b, out_neg=None, rot_out=1, role="vision",
        )
        return ([sv, rec] if sv is not None else [rec])
    raise SystemExit(f"--vision {mode!r}: expected exact, int8, plain8, int8row, or a FITQ 2.0 code (e.g. fq6)")


def vision_record(name: str, tensor: torch.Tensor, mode: str):
    """Single-record wrapper for legacy callers (``exact | int8 | int8row | plain8``)."""
    recs = vision_records(name, tensor, mode)
    return recs[-1]


def _bits_arg(raw: str) -> int | float:
    """Parse --bits for argparse: accepts FITQ 2.0 (0.5..6) widths."""
    from fitq.format.codes import parse_bits
    try:
        return parse_bits(raw, snapshot="2.0")
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _nonneg_int_arg(raw: str) -> int:
    try:
        v = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a non-negative integer >= 0, got {raw!r}") from None
    if v < 0:
        raise argparse.ArgumentTypeError(f"must be a non-negative integer >= 0, got {v}")
    return v


def _positive_int_arg(raw: str) -> int:
    try:
        v = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a positive integer >= 1, got {raw!r}") from None
    if v < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer >= 1, got {v}")
    return v


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--model-settings", default=None, metavar="FILE",
                   help="the model's settings file (fitq/format/models/*.json; default: the one whose match.model_type "
                        "holds config.json's model_type); names and choices only, not a recipe key")
    p.add_argument("--bits", type=_bits_arg, required=True, metavar="{0.5..6}",
                   help="target FITQ 2.0 trellis bit-width (0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6)")
    p.add_argument("--out", required=True, help="output FITQ 2.0 model folder (fitq_manifest.json + .safetensors + "
                                                "tokenizer / chat template / config files copied byte-exact)")
    p.add_argument("--also-out", action="append", default=[], metavar="OUT=WIDTH_MAP|BITS|CODE[:EFFORT]",
                   help="single-pass multi-output conversion (repeatable): emit an additional complete FITQ 2.0 "
                        "output folder sharing the same layer forward pass, weight load/dequant, H_in/H_out capture, "
                        "and Cholesky factorizations with primary --out; tensors resolving to identical quantization "
                        "settings across outputs are encoded once and reused. SPEC is a qf-widthmap/1 JSON file or "
                        "a uniform FITQ 2.0 width/code (e.g. 2, 1.5, fq2, fq2:1x, plain8). Activation carry follows "
                        "the run's carry mode (clean teacher-forced activations on MoE / upstream-off runs, or "
                        "primary-driven upstream error correction when upstream correction is enabled)")
    p.add_argument("--text", default=None, help="tokenized calibration text directory (tokens.pt + manifest.json)")
    p.add_argument("--coverage", default=None, help="MoE: calibration coverage pool dir | auto | none")
    p.add_argument("--hout", default=None, help="output statistics from fitq.convert.hout (default: built in --work)")
    p.add_argument("--hout-internal", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--work", default=None, help="work directory (default: <out>.work); place on fast local storage")
    p.add_argument("--keep-work", action="store_true",
                   help="retain the <out>.work directory after final checkpoint write and verification succeed "
                        "(default: remove <out>.work after verification; never deleted on partial/budget exit 3 or error)")
    p.add_argument("--low-disk-noresume", dest="low_disk", action="store_true",
                   help="delete each work/layers/*.pt checkpoint immediately after copying its bytes into the output "
                        "(disables crash-resume during final assembly; cannot be combined with --keep-work)")
    p.add_argument("--defer-work-cleanup", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--transient", default=None,
                   help="directory for transient layer data (hidden-state streams, expert-call files, in-run "
                        "statistics scratch; default: --work); keep fixed across resumes")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--code", default=None,
                   help="FITQ 2.0 trellis code for --bits (default: fq0p5 .. fq6)")
    p.add_argument("--format", default="2.0", choices=["2.0", "2.0-dev"],
                   help="FITQ 2.0 format identifier (default: 2.0; '2.0-dev' accepted as alias)")
    p.add_argument("--starts", type=int, default=None, choices=[1, 2, 4],
                   help="cyclic tail-biting multi-start count for FITQ 2.0 codes (default: 1; 2 or 4 opt-in)")
    p.add_argument("--allow-lowbit", action="store_true",
                   help="retained as a no-op flag for CLI compatibility")
    p.add_argument("--effort", default=DEFAULTS["effort"],
                   help="search effort label: 1x (default), fast (half-width beam), 2x, or keep<N> "
                        "(pins literal beam keep N at the spec's default unit). Recorded in every tensor entry")
    p.add_argument("--kernel", default=DEFAULTS["kernel"], choices=["auto", "generic"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"], help="rotation sign seed")
    p.add_argument("--damp", type=float, default=DEFAULTS["damp"])
    p.add_argument("--damp-out", type=float, default=DEFAULTS["damp_out"])
    p.add_argument("--lazy", type=int, default=DEFAULTS["lazy"])
    p.add_argument("--calib-bs", type=int, default=DEFAULTS["calib_bs"], help="rows per calibration forward batch")
    p.add_argument("--calib-n", type=int, default=DEFAULTS["calib_n"], help="base text rows (default: all rows)")
    p.add_argument("--row-len", type=int, default=None,
                   help="expected calibration row length in tokens (mismatched text/coverage rows are refused); "
                        "for long rows (8192/16384), set --calib-bs so bs x row_len <= 32768 tokens")
    p.add_argument("--moe-cover-cap", type=float, default=DEFAULTS["moe_cover_cap"])
    p.add_argument("--moe-cover-n", type=int, default=DEFAULTS["moe_cover_n"],
                   help="MoE coverage minimum N: coverage pool rows are read while an expert has fewer tokens; also the "
                        "shrink-blend constant (default: 2 x expert input dimension)")
    p.add_argument("--moe-eps", type=float, default=DEFAULTS["moe_eps"])
    p.add_argument("--clean-dead", default="none", choices=["none", "zero", "empirical"],
                   help="remove dead intermediate neurons of routed experts: none (default; the output is what it is "
                        "without this option) | zero (neurons whose source weights make them exactly inert) | "
                        "empirical (also neurons with a small down column and the smallest shares of their expert's "
                        "output on the calibration tokens, see --clean-dead-epsilon and --clean-dead-weight-limit; "
                        "nothing is known about them on other text). An expert keeps a whole number of 128-neuron "
                        "blocks, at least one, and the kept neurons stay in order. A checkpoint with a narrower "
                        "expert requires the reader feature ragged_expert_intermediate (FORMAT.md section 1.4). Needs "
                        "one-sided routed experts (--moe-experts onesided)")
    p.add_argument("--clean-dead-shares", default=None, metavar="PATH",
                   help="--clean-dead empirical (required): output shares recorded by the sensitivity stage run with "
                        "--record-shares (its clean_dead_contrib.safetensors or the directory holding it); a neuron "
                        "is judged by the larger of its share there and in this conversion's own pass. The file must "
                        "not change while a conversion runs; its SHA-256 is in the resume identity, so a resume with "
                        "another file is refused")
    p.add_argument("--clean-dead-epsilon", type=float, default=None, metavar="EPS",
                   help="--clean-dead empirical: per expert, the neurons with the smallest output shares "
                        "(|h_j| * ||down_j|| / ||y||, largest over the calibration tokens) are removed as long as "
                        "their shares sum to at most EPS and whole 128-neuron blocks are freed; 0 removes only "
                        "neurons that contributed exactly 0 in FP32 on every calibration token. EPS bounds "
                        "the change of the expert's output on the calibration tokens only. A finite number >= 0 "
                        "(default 1e-3)")
    p.add_argument("--clean-dead-weight-limit", type=float, default=None, metavar="T",
                   help="--clean-dead empirical: a neuron can be removed by its share only when the norm of its down "
                        "column is below T times the 90th percentile of its expert's down-column norms (source "
                        "weights, all neurons of the expert); the others neither go nor count towards EPS. A finite "
                        "number above 0 (default 0.1). It cannot be switched off: by the shares alone, neurons that "
                        "never fired on the calibration tokens go, and on other text such a neuron can carry a whole "
                        "expert output")
    p.add_argument("--clean-dead-min-tokens", type=int, default=None, metavar="N",
                   help="--clean-dead empirical: routed tokens an expert needs in this conversion before neurons "
                        "are removed by their shares; below it the expert is cleaned as with zero. An integer >= 1 "
                        "(default 1): an expert that no token reached has no shares to judge it by")
    p.add_argument("--ad-cap", type=_nonneg_int_arg, default=0, metavar="N",
                   help="routed-expert Ad (down-input prior) cap-once-warm threshold in routed tokens per expert "
                        "(0 = off / unlimited, default; e.g. 4096 skips Ad updates once an expert reaches N routed "
                        "tokens while keeping Hall, R, Rd, gsum, n full and normalizing Ad unbiasedly by its exact "
                        "accumulated token count)")
    p.add_argument("--rot-in-max", type=int, default=DEFAULTS["rot_in_max"], action=_ExplicitRotInMaxAction,
                   help="cap of the input Hadamard block size for all inputs (default: 128 on FITQ 2.0; pass 0 for uncapped)")
    p.add_argument("--single-node", action="store_true",
                   help="opt-in wide input Hadamard blocks on row-parallel inputs (o_proj, out_proj, down_proj, down) "
                        "for 1-2 node deployments (default caps cut inputs at 128 for out-of-the-box multi-node TP)")
    p.add_argument("--rot-out-max", type=int, default=DEFAULTS["rot_out_max"],
                   help="cap of the output Hadamard block size (default: 128; MoE experts require 128)")
    p.add_argument("--rounding", default=DEFAULTS["rounding"], choices=["twosided", "onesided"],
                   help="twosided (default: block LDLQ with output statistics, except --onesided and MoE "
                        "dense linears per --moe-dense) | onesided (input-Hessian LDLQ only; skips H_out)")
    p.add_argument("--onesided", default=None, help="comma list of linears rounded one-sided (default: the model "
                                                    "settings' rounding.onesided)")
    p.add_argument("--hout-seed", type=int, default=DEFAULTS["hout_seed"])
    p.add_argument("--hout-experts", default=None, choices=["off", "loop", "grouped_seq"],
                   help="the arithmetic the output statistics must have (fitq.convert.hout --experts; the manifest's `arith`): "
                        "off = skip routed-expert H_out (default when --moe-experts onesided); loop / grouped_seq = "
                        "build routed-expert H_out. When omitted under --moe-experts onesided, any existing hout dir "
                        "(with or without routed-expert H_out) is accepted")
    p.add_argument("--hout-sums", default="ieee", choices=["ieee", "bf16", "split"],
                   help="the statistics' product / sum arithmetic the output statistics must have (fitq.convert.hout --sums; "
                        "the manifest's `arith`): statistics of another arithmetic are refused; built here with it. "
                        "Recipe key hout_sums when not ieee")
    p.add_argument("--hout-kl-mask", default="auto", choices=["auto", "off"],
                   help="assistant-only KL mask policy for H_out: auto (default) | off")
    p.add_argument("--role-code", action="append", default=[],
                   metavar="ROLE=CODE[:EFFORT]|ROLE=plain8|ROLE=exact",
                   help="per-role code of the trunk (repeatable): ROLE one of the model's packed trunk roles "
                        "(e.g. attn, linear_attn, mlp, shared, experts); CODE a FITQ 2.0 code (fq0p5..fq6) with its "
                        "effort, plain8 (8-bit, one-sided), or exact (as shipped; not for experts)")
    p.add_argument("--width-map", default=None, metavar="FILE",
                   help="budget mode: per-tensor / per-group widths (qf-widthmap/1 JSON; fitq/convert/widthmap.py); wins "
                        "over --role-code and over the --protect floor (tiny-exact still applies)")
    p.add_argument("--allow-split-groups", action="store_true",
                   help="--width-map: allow different codes inside a single expert group (per-expert widths). "
                        "Recorded as recipe.width_map.allow_split")
    p.add_argument("--protect", default="auto", choices=["auto", "on", "off"],
                   help="protection rule (fitq/convert/protect.py): tiny every-token tensors are stored exact; "
                        "auto = every-token tensors above the bulk usage threshold get a 4-bit floor; "
                        "on = all every-token tensors get the floor; off = disabled")
    p.add_argument("--protect-tiny-exempt", default="", metavar="ROLE[,ROLE]",
                   help="--protect: comma-separated trunk roles exempt from the tiny-exact override (keep the "
                        "role table or width map width instead; e.g. `mixer,ple_proj`)")
    p.add_argument("--expert-stats", default="blend", choices=["blend", "routed", "all"],
                   help="routed-expert input statistics: blend = routed tokens shrunk toward layer-wide tokens by "
                        "coverage (default) | routed = routed tokens only | all = all tokens of the layer")
    p.add_argument("--full-stats", action="store_true",
                   help="compute full unrotated original-basis diagnostic proxy/error metrics for routed experts "
                        "(off by default; rotated-basis wmse runaway guard remains active)")
    p.add_argument("--dense-only", action="store_true",
                   help="diagnostic check: with --layers, round dense parts only (routed experts stay original) and write no file")
    p.add_argument("--vision", default=DEFAULTS["vision"], type=ends_value("vision"),
                   metavar="exact|int8|plain8|int8row|omit|CODE[:EFFORT]",
                   help="vision tower weights: exact (default, as shipped) | int8/plain8 (16-aligned 2D .weight as "
                        "unrotated plain8, others exact) | fq4..fq6 (H=I rotated trellis on 16-aligned 2D .weight, "
                        "others exact) | int8row (legacy u8+fp16) | omit (drop all vision-tower tensors)")
    p.add_argument("--moe-dense", default=DEFAULTS["moe_dense"], choices=["onesided", "twosided"],
                   help="MoE models: dense linears one-sided (default) or two-sided (routed experts use --moe-experts)")
    p.add_argument("--moe-experts", default=None, choices=["twosided", "onesided"],
                   help="MoE models, trunk layers: routed experts onesided (default, skips routed-expert H_out) "
                        "or twosided; dense linears follow --moe-dense; --rounding onesided forces one-sided everywhere")
    p.add_argument("--moe-keep", type=int, default=None, metavar="N", help=argparse.SUPPRESS)
    p.add_argument("--mtp", default=DEFAULTS["mtp"], type=ends_value("mtp"), metavar="packed4|asshipped|omit|keep|CODE[:EFFORT]",
                   help="MTP / drafting block: packed4 (default) = packed with fq4, two-sided (needs MTP output "
                        "statistics); CODE[:EFFORT] = any FITQ 2.0 code; asshipped = stored exact; keep = fq6; "
                        "omit = omit all mtp.* tensors (for external drafters such as DFlash2). Model settings "
                        "without a drafting pass store the block exact: only asshipped, omit and keep are accepted")
    p.add_argument("--mtp-code", default=None, type=ends_value("mtp"), metavar="CODE[:EFFORT]",
                   help="--mtp packed4: explicit code for the drafting block (equivalent to --mtp CODE[:EFFORT])")
    p.add_argument("--mtp-experts", "--drafter-experts", dest="mtp_experts", default=None,
                   type=ends_value("mtp_experts"), metavar="CODE[:EFFORT]|plain8|int8",
                   help="MTP / drafting block routed experts override (default: follow --mtp): "
                        "any FITQ 2.0 CODE[:EFFORT], plain8, or int8; requires quantized --mtp")
    p.add_argument("--head", default=DEFAULTS["head"], type=ends_value("head"),
                   metavar="plain8|int8row|exact|packed4|CODE[:EFFORT]",
                   help="output layer (lm_head): plain8 (default), int8row (non-rotated per-row int8; required for "
                        "non-16-aligned shapes), exact (source dtype), packed4 (fq4), or CODE[:EFFORT]; "
                        "uses one-sided LDLQ on the head Hessian for rotated/packed modes")
    p.add_argument("--table", default=DEFAULTS["table"], type=ends_value("table"),
                   metavar="exact|int8row|CODE[:EFFORT]",
                   help="n-gram lookup table (PLE models): exact = as shipped (default) | int8row | CODE[:EFFORT] = "
                        "trellis-packed rows (packedrow; CUDA); one resumable part per shard")
    p.add_argument("--embedding", default="int8row", type=ends_value("embedding"),
                   metavar="int8row|exact|CODE[:EFFORT]",
                   help="token embedding: int8row (default) | exact (as shipped) | CODE[:EFFORT] = trellis-packed "
                        "rows (packedrow; CUDA)")
    p.add_argument("--layers", default=None,
                   help="a-b or a list 'a,b-c,d': convert only these decoder layers (partial file, flagged)")
    p.add_argument("--with-ends", action="store_true",
                   help="with --layers (last layer included, all layers forwarded): also include MTP, output layer, "
                        "embedding, and all non-decoder tensors")
    p.add_argument("--fingerprint", action="store_true",
                   help="also write original-basis weight fingerprints per layer")
    p.add_argument("--budget-min", type=float, default=None, help="stop (exit 3, resumable) before exceeding this")
    p.add_argument("--expert-workers", action="store_true",
                   help="this process (the lead: capture, dense parts, file) shares each layer's routed-expert chunks "
                        "with card workers started with --worker on the same command (result identical)")
    p.add_argument("--worker", action="store_true",
                   help="card worker of a running --expert-workers conversion (same command and work dir): rounds "
                        "the expert chunks it claims, writes nothing else")
    p.add_argument("--stop-before-write", action="store_true",
                   help="exit 4 once all layers are quantized and saved, before assembling output files (rerun the same "
                        "command with --device cpu to assemble without a GPU)")
    p.add_argument("--write-procs", type=int, default=None,
                   help="worker processes for final checkpoint assembly (byte-identical output for any count; 1 = serial; "
                        "default: up to 12 x 2 threads). Not a signature input")
    p.add_argument("--write-threads", type=int, default=2,
                   help="--write-procs > 1: torch / OpenMP threads per write process (serial write uses --threads)")
    p.add_argument("--shard-gb", type=float, default=0.0, metavar="GIB",
                   help="split FITQ 2.0 safetensors payload into <= GIB GiB shards (0 = single model.safetensors; "
                        "not a signature input)")
    p.add_argument("--read-threads", type=int, default=4,
                   help="threads reading each decoder layer's checkpoint tensors in 64 MiB pieces (0 = single-threaded)")
    p.add_argument("--idle-exit-min", type=float, default=None,
                   help="--worker: exit 3 after this many minutes without an open expert chunk (releases the card "
                        "while the lead captures; the run script restarts it when chunks exist)")
    p.add_argument("--pipeline", type=int, default=0, metavar="K",
                   help="--expert-workers lead, streamed MoE: capture up to K layers ahead; each captured layer's "
                        "dense part becomes a task (<transient>/capture/L###.dense.pt) any card process claims like an "
                        "expert chunk; with K layers open the lead works on the oldest like a worker until it is "
                        "assembled (result identical; not in the recipe, run.json only). 0 = the serial lead")
    p.add_argument("--lead-claim-idle-min", type=float, default=10.0, metavar="M",
                   help="--pipeline lead: it takes an open dense task or expert chunk itself only when no live --worker "
                        "(registered in <work>/workers) started, claimed or saved work, or polled for work (once a "
                        "minute while idle) within M minutes, or none is alive; meanwhile it waits for the workers (a "
                        "leftover chunk after a restart is theirs, not the lead's shared card's). 0 = it always takes "
                        "open work (the rule before). Scheduling only: not a signature input")
    p.add_argument("--lead-claim-grace-min", type=float, default=10.0, metavar="G",
                   help="--pipeline lead with --lead-claim-idle-min > 0: while no --worker has registered since its "
                        "own start (a restart, or a fresh start whose workers come only once the first calls exist), "
                        "it takes no open work for G minutes counted from when it first found open work; after G, or "
                        "once a worker registered and is gone again, the --lead-claim-idle-min rule alone. 0 = no "
                        "grace. Scheduling only: not a signature input")
    p.add_argument("--tap-chunk", type=int, default=DEFAULTS["tap_chunk"], metavar="N",
                   help="routed experts per Hessian tap and per claim (the unit a card process claims: <parts>/t####"
                        ".claim), a multiple of the 16 experts of a saved part. Smaller = more, shorter claims per "
                        "layer (better spread over the cards; each tap reads the layer's calls once more). The same "
                        "records for any N (each expert's statistics are its own); recorded as recipe.tap_chunk, so "
                        "the lead and its workers must agree (the signature refuses a mix)")
    p.add_argument("--stream-dirs", default=None, metavar="DIR0,DIR1",
                   help="streamed: the hidden-state stream files of parity 0 (<name>.h0.bin) in DIR0 and of parity 1 "
                        "in DIR1 (every layer reads one parity and writes the other: two drives share the stream "
                        "traffic; the calls and dense tasks stay in <transient>/capture). Default: <transient>/streams "
                        "for both. Recorded in <transient>/streams/placement.json at the first start; a resume or "
                        "a worker with other dirs is refused. Placement only: not a signature input")
    p.add_argument("--disk-floor", action="append", default=[], metavar="DIR=GB",
                   help="keep GB (1e9 bytes) free on the drive holding DIR (repeatable; e.g. the system disk =100): "
                        "before each layer's capture the lead checks every floor against what the run still writes "
                        "there (stream files not yet allocated; on the drive of <transient>/capture also the largest "
                        "layer's calls so far) and waits (assembling open layers, logging DISK FLOOR) until it holds. "
                        "Not a signature input")
    p.add_argument("--capture-spill", action="store_true",
                   help="streamed MoE (OFF by default: the recorded expert calls on the host, as before): the lead's "
                        "expert recorder writes each recorded call as a shard to <transient>/capture/L###.spill.* "
                        "at once (one call on the host), the calls file L###.calls.pt becomes the shards' index and "
                        "every reader (lead, --worker) streams the shards in the same order: the same records; costs "
                        "transient-disk bytes (= the calls file's). Not in the recipe or the signature (run.json only): "
                        "a work directory resumes with either setting and the lead and workers need not agree (a "
                        "reader takes a list or an index alike; only the lead writes calls files)")
    p.add_argument("--capture-shards", type=int, default=1, metavar="K",
                   help="streamed capture (OFF by default: 1 = the serial capture): each decoder layer's base and pool "
                        "rows cut into K slices of whole batches, taken by this process and the run's --worker "
                        "processes (one capture per card at a time) and merged in row order (fitq/convert/runtime/capshard.py): "
                        "the same expert calls, coverage and output rows; the input statistics differ only by the "
                        "order of fp64 additions. In the signature when > 1 (the lead and every --worker give the "
                        "same K; any number of processes, even the lead alone, runs the K slices). Not with the "
                        "correction, --position-weights, --round-from, --mode inmemory. With --record-to: "
                        "--worker processes take slices too")
    p.add_argument("--record-to", default=None, metavar="DIR",
                   help="capture once, round many (damage campaigns; not in the recipe): forward the ORIGINAL model "
                        "through the last --layers layer exactly as a conversion does and keep each --layers layer's "
                        "recording in DIR (L###.calls.pt + its spilled calls, L###.dense.pt = the input statistics, "
                        "recording.json = what was recorded from which inputs); nothing is rounded. Needs "
                        "--capture-spill, --mode streamed, the correction off")
    p.add_argument("--round-from", default=None, metavar="DIR",
                   help="a --record-to recording: round the --layers layers from it without any forward (its inputs "
                        "- model, text, pool, rows, batching, coverage rule - must be this run's); the same records "
                        "as a conversion of those layers. --expert-workers / --worker share the chunks as usual; the "
                        "recording is only read")
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"],
                   help="within-layer MoE expert CPU offload: auto (default, triggers only when a layer's experts "
                        "exceed GPU VRAM headroom; zero overhead when they fit) | always (keep routed experts in "
                        "CPU RAM and stream chunks to GPU) | never (always load full layer onto GPU). "
                        "Execution/memory only: not a recipe or signature input")
    p.add_argument("--offload-expert-chunk", type=_positive_int_arg, default=None, metavar="N",
                   help="experts per GPU transfer chunk when --offload-experts is active (default: auto-sized to "
                        "<= 4 GiB/chunk, aligned to 16). Execution/memory only: not a recipe or signature input")
    p.add_argument("--expert-source", default="auto", choices=["auto", "mmap", "copy"],
                   help="how offloaded routed experts are held in host RAM: auto (default — uses mmap on POSIX when "
                        "supported and offload is not disabled, else copy) | mmap (read-only views into the "
                        "checkpoint's own mapped files) | copy (materialized private copy per process). "
                        "Execution/memory only: not a recipe or signature input")
    return p


def model_defaults(st=None) -> dict:
    """DEFAULTS with the model's own defaults: its --onesided list (settings rounding.onesided) and its recipe block
    (settings `recipe`: the switches measured to help on THAT model; no settings: the decided recipe)"""
    if st is None:
        return DEFAULTS
    return dict(DEFAULTS, onesided=",".join(st.onesided)) | {k: v for k, v in st.recipe.items() if k in DEFAULTS}


def apply_model_recipe(a, st, argv) -> None:
    """The settings' recipe block as defaults: every key is a convert option (its dest); an option given on the
    command line wins. Qwen's settings have no recipe block (the decided recipe = DEFAULTS)."""
    dests = {x.dest: x.option_strings for x in parser()._actions if x.option_strings}
    given = set(sys.argv[1:] if argv is None else argv)
    for k, v in st.recipe.items():
        if k not in dests or k in CHUNKING:
            raise SystemExit(f"model settings {st.name}: recipe key {k!r} is not a convert option")
        if not any(o in given or any(g.startswith(o + "=") for g in given) for o in dests[k]):
            setattr(a, k, v)


# Architecture-kind defaults: dense models enable upstream error correction (layer-level, lam=0.5, rho=0.25);
# MoE models keep upstream correction off and round dense projections two-sided (requiring --coverage DIR | auto | none).
# Only applied when neither the CLI nor the model's recipe block sets the switch; --mode inmemory dense runs keep
# upstream correction off. Set FITQ_UPSTREAM=0 to disable dense upstream correction for pipeline/IO testing.
KIND_DEFAULTS = {"dense": {"upstream_lambda": 0.5, "upstream_rho": 0.25}, "moe": {"moe_dense": "twosided"}}


def code_set_of(a) -> str:
    """Return the FITQ 2.0 code set snapshot of the run's ``--format``."""
    from fitq.format.codes import code_set
    return code_set(getattr(a, "format", "2.0"))


def kind_defaults(a, st, argv) -> None:
    a.upstream_lambda = float(getattr(a, "upstream_lambda", 0.0))
    a.upstream_rho = float(getattr(a, "upstream_rho", 0.0))
    dests = {x.dest: x.option_strings for x in parser()._actions if x.option_strings}
    given = set(sys.argv[1:] if argv is None else argv)
    kind = "moe" if st.moe else "dense"
    if kind == "dense":
        if os.environ.get("FITQ_UPSTREAM", "1").strip().lower() in ("0", "false", "no", "off"):
            return
        model_path = getattr(a, "model", None)
        if model_path is not None:
            from fitq.budget.fisher_stage import is_looped_architecture

            if is_looped_architecture(None, st=st, model_dir=model_path):
                return
    for k, v in KIND_DEFAULTS[kind].items():
        if k in st.recipe:
            continue
        if k in dests and any(o in given or any(g.startswith(o + "=") for g in given) for o in dests[k]):
            continue
        setattr(a, k, v)


def resolve_mtp(a, st, argv) -> None:
    """Refuse an --mtp / --mtp-code / --mtp-experts value that the model settings can't apply; ``keep`` becomes the
    default code. Without a drafting pass the drafter (every ``mtp*`` role) is stored exact, and ``a.mtp``, so the
    recipe too, says so. A checkpoint without a drafter keeps its value."""
    given = any(str(g).partition("=")[0] == "--mtp" for g in (sys.argv[1:] if argv is None else argv))
    if st is not None and st.drafting is None and any(role.startswith("mtp") for role, *_ in st.table):
        from fitq.budget.inspect_model import AutoMapError, resolve_drafter_mode
        from fitq.convert.ckpt import Checkpoint
        with Checkpoint(a.model) as ck:
            has_drafter = any(st.classify(k)[0].startswith("mtp") for k in ck.map)
        try:
            mode = resolve_drafter_mode(a.mtp if given else None, st, has_drafter, code=a.mtp_code, experts=a.mtp_experts)
        except AutoMapError as e:
            raise SystemExit(str(e)) from None
        if has_drafter and mode == "exact" and a.mtp not in ("asshipped", "omit"):
            a.mtp = "exact"
    if a.mtp == "keep":
        from fitq.budget.rules import DRAFTER_DEFAULT
        a.mtp = DRAFTER_DEFAULT


def role_checks(a, moe: bool) -> None:
    """Startup refusals of a process's role switches (lead --expert-workers [--pipeline K], card --worker, --dense-only,
    the correction), from the arguments and the model kind alone; drivers check their emitted lines with it."""
    if a.pipeline < 0 or (a.pipeline and not a.expert_workers):
        raise SystemExit(f"--pipeline {a.pipeline}: K >= 1 is for the lead of a conversion with card "
                         f"workers (--expert-workers; --worker processes take no --pipeline); 0 = off")
    up_l, up_r = getattr(a, "upstream_lambda", 0.0), getattr(a, "upstream_rho", 0.0)
    if (up_l or up_r) and (up_l < 0 or up_r < 0 or a.pipeline):
        raise SystemExit("upstream error correction requires --pipeline 0 (the compressed "
                         "stream of layer l must exist before layer l+1's capture)")
    if a.dense_only and (not a.layers or a.expert_workers or a.worker):
        raise SystemExit("--dense-only: a check of some --layers in one process (no workers), no file")
    if a.worker and a.expert_workers:
        raise SystemExit("--worker and --expert-workers are exclusive (one lead, any number of workers)")
    k = getattr(a, "capture_shards", 1)
    if k < 1 or (k > 1 and a.round_from):
        raise SystemExit(f"--capture-shards {k}: K >= 1; K > 1 not allowed with --round-from")
    ad_cap = int(getattr(a, "ad_cap", 0) or 0)
    if ad_cap < 0:
        raise SystemExit(f"--ad-cap {ad_cap}: must be >= 0 (0 = off / unlimited)")
    from fitq.convert.clean_dead_shares import check_options as clean_dead_shares_checks
    clean_dead_shares_checks(a)
    if getattr(a, "clean_dead", "none") != "none" and effective_moe_experts(a) == "twosided":
        raise SystemExit("--clean-dead needs --moe-experts onesided (per-expert output statistics are kept per "
                         "128-neuron block of the original neuron order)")


def resolve_mtp_choices(a):
    """Resolve ``(mtp_choice, mtp_experts_choice)`` from parsed driver args; fail closed on invalid combos."""
    starts = effective_starts(a)
    mtp_choice = ends_choice("mtp", a.mtp, a.kernel, starts=starts)
    if a.mtp_code:   # explicit MTP code override when --mtp packed4 / keep
        if a.mtp != "packed4":
            raise SystemExit("--mtp-code: only with --mtp packed4")
        mtp_choice = ends_choice("mtp", a.mtp_code, a.kernel, starts=starts)
    mtp_choice = None if mtp_choice in ("exact", "asshipped", "omit") else mtp_choice   # CodeChoice or "plain8"
    raw_me = getattr(a, "mtp_experts", None)
    if raw_me is None:
        return mtp_choice, None
    if mtp_choice is None:
        raise SystemExit(
            f"--mtp-experts / --drafter-experts cannot be combined with --mtp {a.mtp!r} "
            "(requires a quantized --mtp mode)"
        )
    if raw_me == "int8":
        a.mtp_experts = "plain8"
    return mtp_choice, ends_choice("mtp_experts", raw_me, a.kernel, starts=starts)


def check_mtp_experts_present(arch, st, mtp_experts_choice) -> None:
    """Fail closed when ``--mtp-experts`` / ``--drafter-experts`` is given for a model without quantized MTP experts."""
    if mtp_experts_choice is not None and not (
        arch.has_mtp and any(st.classify(k) == ("mtp_experts", "packed") for k in arch.ck.map)
    ):
        raise SystemExit(
            "--mtp-experts / --drafter-experts requires a model with quantized MTP routed experts (mtp_experts)"
        )


def _mtp_ctx(ctx, mtp_choice, a, *, force_onesided: bool = False, mtp_experts_choice=None):
    """Shared MTP LayerCtx for both lead and expert-worker paths: applies --mtp choice and optional
    --mtp-experts override, clears trunk-only role/width/protect/moe_keep overrides, matches
    effective_moe_experts(a), and starts with fresh signs_done. When ``force_onesided`` is True
    (fused fisher H_out without ``mtp.pt``), forces one-sided rounding for MTP."""
    extra = (
        {"twosided": False, "dense_twosided": False, "experts_twosided": False}
        if force_onesided
        else {"experts_twosided": effective_moe_experts(a) == "twosided"}
    )
    return dataclasses.replace(
        ctx,
        choice=mtp_choice,
        expert_names=None,  # Drafting records acquire their final role only at commit.
        role_choice=({"experts": mtp_experts_choice} if mtp_experts_choice is not None else {}),
        width_choice={},
        protect=None,
        moe_keep=0,
        signs_done=set(),
        **extra,
    )


def effective_starts(a) -> int:
    """Resolve effective cyclic multi-start count when CLI ``--starts`` is omitted (default: 1)."""
    raw = getattr(a, "starts", None)
    if raw is not None:
        return int(raw)
    return 1


def recipe_of(a, choice, st=None) -> dict:
    defaults = dict(model_defaults(st))
    defaults["rot_in_max"] = resolve_rot_in_max(defaults.get("rot_in_max"), fitq_fmt="2.0")
    if a.onesided is None:
        a.onesided = defaults["onesided"]
    a.rot_in_max = effective_rot_in_max(a)
    if getattr(a, "single_node", False):
        a.rot_in_sharded_max = None
    else:
        a.rot_in_sharded_max = validate_rot_in_sharded_max(getattr(a, "rot_in_sharded_max", DEFAULTS["rot_in_sharded_max"]))
    r = {k: canonical_value(getattr(a, k)) if k in CODE_OPTS else getattr(a, k, DEFAULTS[k]) for k in DEFAULTS}
    r.update(effort=choice.effort, end=choice.end, code=choice.name, bits=a.bits)
    dev = {}
    if getattr(a, "single_node", False):
        dev["single_node"] = True
    if effective_starts(a) != 1:
        r["starts"] = dev["starts"] = effective_starts(a)
    r["format"] = dev["format"] = getattr(a, "format", "2.0")
    for k, v in defaults.items():
        if v is not None and getattr(a, k) != v and k not in CHUNKING:   # chunking: recorded, never a deviation
            dev[k] = canonical_value(getattr(a, k)) if k in CODE_OPTS else getattr(a, k)
    if a.code is not None and canonical_value(a.code) != choice.name:
        dev["code"] = choice.name
    from fitq.format.codes import code_info, default_code, default_effort
    cs = code_set_of(a)
    if choice.name != default_code(a.bits, cs):
        dev["code"] = choice.name
    want = default_effort(choice.name, cs)
    if choice.effort != want:
        dev["effort"] = choice.effort
    if choice.end != code_info(choice.name)["ends"][0]:
        dev["end"] = choice.end
    for k in ("hout_legacy", "layers", "with_ends", "dense_only"):
        if getattr(a, k, None):
            dev[k] = Path(getattr(a, k)).name if k == "hout_legacy" else getattr(a, k)
    if a.coverage == "none":
        dev["coverage"] = a.coverage
    if a.expert_stats != (st.recipe.get("expert_stats", "blend") if st else "blend"):   # not the model's own
        r["expert_stats"] = dev["expert_stats"] = a.expert_stats
    if a.hout_experts is not None and a.hout_experts != "loop":   # recorded only when explicitly not loop
        r["hout_experts"] = dev["hout_experts"] = a.hout_experts
    if a.hout_sums != "ieee":      # recorded only when not today's statistics arithmetic
        r["hout_sums"] = dev["hout_sums"] = a.hout_sums
    me = effective_moe_experts(a)
    r["moe_experts"] = me
    if me != "onesided":
        dev["moe_experts"] = me
    mk = effective_moe_keep(a)
    r["moe_keep"] = mk
    if mk != MOE_KEEP_DEFAULT:
        dev["moe_keep"] = mk
    up_l, up_r = getattr(a, "upstream_lambda", 0.0), getattr(a, "upstream_rho", 0.0)
    if up_l or up_r:
        r["upstream"] = dev["upstream"] = dict(form="measured-eta/layer", lam=up_l, rho=up_r)
    if st is not None and st.recipe:   # the model's own defaults (settings recipe block), with its settings file
        r["model_recipe"] = dict(settings=st.record(), switches=dict(sorted(st.recipe.items())))
    if a.role_code:              # recorded only when given: the decided recipe's files keep their recipe keys
        r["role_code"] = dev["role_code"] = role_code_table(a.role_code, st, default_effort_override=a.effort)
    if a.mtp_code:               # recorded only when given (default: the 4-bit default code, the decided recipe's keys)
        r["mtp_code"] = dev["mtp_code"] = canonical_value(a.mtp_code)
    if getattr(a, "mtp_experts", None):   # recorded only when given (default: follows --mtp)
        r["mtp_experts"] = dev["mtp_experts"] = canonical_value(a.mtp_experts)
    if getattr(a, "width_map", None):   # recorded only when given (budget mode)
        from fitq.convert.widthmap import read as width_read   # the resolved choices are added by main (recipe.width_map.choices)
        dev["width_map"] = dict(sha256=width_read(a)[1], allow_split=a.allow_split_groups)
        r["width_map"] = dict(dev["width_map"])
    if getattr(a, "embedding", "int8row") != "int8row":   # recorded only when not the default int8 rows
        r["embedding"] = dev["embedding"] = canonical_value(a.embedding)
    ad_cap = int(getattr(a, "ad_cap", 0) or 0)
    if ad_cap > 0:
        r["ad_cap"] = dev["ad_cap"] = ad_cap
    if getattr(a, "clean_dead", "none") != "none":   # recorded only when on: files without cleaning keep their keys
        from fitq.convert.clean_dead_shares import recipe_entry   # empirical: its rule, digest of the share file
        r["clean_dead"] = dev["clean_dead"] = dict(mode=a.clean_dead, **recipe_entry(a))
    r["deviations"] = dev
    return r


def role_code_table(specs: list, st=None, default_effort_override: str | None = None) -> dict:
    """--role-code values -> {role: "code:effort" | "plain8" | "exact"}, checked."""
    from fitq.format import codes
    from fitq.format.codes import code_info, default_effort, effort_ok, efforts_of, resolve_effort
    from fitq.convert.roles import PACKED_ROLES
    roles = st.role_code_roles if st is not None else tuple(sorted(PACKED_ROLES - {"mtp_fc"}))
    out = {}
    for s in specs:
        role, sep, val = s.partition("=")
        if not sep or role not in roles:
            raise SystemExit(f"--role-code {s!r}: ROLE=CODE[:EFFORT] with ROLE one of {list(roles)} (MTP "
                             f"layers follow --mtp, the head --head)")
        if role in out:
            raise SystemExit(f"--role-code: role {role} given twice")
        if val in ("plain8", "exact"):
            if role == "experts" and val == "exact":
                raise SystemExit("--role-code experts=exact: routed experts must be FITQ 2.0 packed or plain8")
            out[role] = val
            continue
        code, _, effort = val.partition(":")
        code = codes.code_name(code)
        try:
            code_info(code)
        except ValueError as e:
            raise SystemExit(f"--role-code {s!r}: {e} (or plain8, exact)") from None
        if not effort:
            effort = resolve_effort(code, default_effort_override, fallback_default=True) or default_effort(code)
        else:
            if not effort_ok(code, effort):
                raise SystemExit(f"--role-code {s!r}: effort {effort!r}; {code} has {efforts_of(code)}")
            effort = resolve_effort(code, effort, fallback_default=False) or effort
        if not effort_ok(code, effort):
            raise SystemExit(f"--role-code {s!r}: effort {effort!r}; {code} has {efforts_of(code)}")
        out[role] = f"{code}:{effort}"
    return dict(sorted(out.items()))


def role_choices(a, choice, st=None) -> dict:
    """{role: CodeChoice | "plain8" | "exact"} of --role-code."""
    from fitq.format.codes import CodeChoice
    out = {}
    for role, v in (role_code_table(a.role_code, st, default_effort_override=a.effort) if a.role_code else {}).items():
        if v in ("plain8", "exact"):
            out[role] = v
            continue
        code, _, effort = v.partition(":")
        if code == choice.name and effort == choice.effort:
            out[role] = choice
            continue
        try:
            from fitq.format import codes as _codes
            out[role] = CodeChoice(code, effort, None, a.kernel,
                                   snapshot=_codes.SNAPSHOT, starts=effective_starts(a))
        except ValueError as e:
            raise SystemExit(f"--role-code {role}={v}: {e}") from None
    return out


# the storage names --mtp / --head / --table / --embedding / --vision take besides CODE[:EFFORT]
END_NAMED = {
    "mtp": ("packed4", "asshipped", "exact", "plain8", "int8", "omit", "keep"),
    "mtp_experts": ("packed4", "plain8", "int8"),
    "head": ("plain8", "int8", "packed4", "int8row", "exact"),
    "table": ("exact", "int8row", "int8"),
    "embedding": ("int8row", "int8", "exact"),
    "vision": ("exact", "int8", "int8row", "plain8", "omit"),
}


def ends_value(opt: str):
    """argparse type of --mtp / --head / --table / --embedding / --vision: a name of END_NAMED[opt] or CODE[:EFFORT]."""
    def check(value: str) -> str:
        from fitq.format.codes import ALL_CODES
        if value in END_NAMED[opt] or value.partition(":")[0] in ALL_CODES:
            return value
        raise argparse.ArgumentTypeError(f"{value!r}: one of {list(END_NAMED[opt])} or CODE[:EFFORT]")
    return check


def ends_choice(opt: str, value: str, kernel: str = "auto", *, starts: int = 1):
    """--mtp / --head / --table / --embedding / --vision value -> canonical mode or CodeChoice."""
    from fitq.format import codes as _codes
    from fitq.format.codes import CodeChoice, default_code
    if value not in END_NAMED[opt]:
        code, _, effort = value.partition(":")
        try:
            if effort and not _codes.effort_ok(code, effort):
                raise SystemExit(f"--{opt} {value!r}: effort {effort!r}; {code} has {_codes.efforts_of(code)}")
            eff_res = _codes.resolve_effort(code, effort, fallback_default=False) if effort else None
            return CodeChoice(code, eff_res, None, kernel, snapshot=_codes.SNAPSHOT, starts=starts)
        except ValueError as e:
            raise SystemExit(f"--{opt} {value!r}: {e} (or one of {list(END_NAMED[opt])})") from None
    if value == "packed4":
        return CodeChoice(default_code(4), None, None, "auto" if opt == "table" else kernel,
                          snapshot=_codes.SNAPSHOT, starts=starts)
    if value == "int8":
        return "int8row" if opt in ("table", "embedding") else "plain8"
    if opt == "mtp" and value == "asshipped":
        return "exact"
    return value


def exact_stored(stats: dict, width_choice: dict) -> set:
    """checkpoint names written exact from the checkpoint beyond the role table: protected to exact (--protect) or
    mapped exact (--width-map); records_out skips a name already written by the layers"""
    out: set[str] = set()
    for k, v in stats.items():
        if v.get("protected") == "exact":
            out.add(k)
            out.add(k + ".weight")
    for u, c in width_choice.items():
        if c == "exact":
            out.add(u)
            out.add(u + ".weight")
    return out


def hout_expect(model_id: dict, rows_text: dict, seed: int, posw: dict | None = None,
                experts: str = "loop", sums: str = "ieee", *,
                kl_mask_sha256: str | None = None,
                valid_mask_sha256: str | None = None,
                domain_weight_sha256: str | None = None) -> dict:
    """What the output statistics must have been built for (fitq.convert.sources.HoutSource checks the manifest): model,
    text rows, label seed, optional position weights, KL/valid masks, domain weights, and statistics arithmetic."""
    from fitq.convert.hout import arith_record
    arith = arith_record(experts, sums)
    return {"model": json.loads(json.dumps(model_id)), "text": rows_text, "seed": seed,
            "position_weights": json.loads(json.dumps(posw)) if posw is not None else None,
            "kl_mask_sha256": kl_mask_sha256,
            "valid_mask_sha256": valid_mask_sha256,
            "domain_weight_sha256": domain_weight_sha256,
            "arith": arith or None}


def banner(rec: dict):
    dev = rec["deviations"]
    print("=" * 100)
    print(f"fitq.convert.driver: code {rec['code']} ({rec['bits']} bits) effort {rec['effort']} end {rec['end']}")
    if not dev:
        print("decided recipe: no deviations")
    else:
        print("DEVIATIONS FROM THE DECIDED RECIPE (stored in the file):")
        for k, v in sorted(dev.items()):
            tag = (" [TEST-ONLY]" if k == "hout_legacy" else
                   " [REFERENCE]" if k in REFERENCE_OPTS or k == "code" else "")
            print(f"  {k} = {v}{tag}")
    print("=" * 100, flush=True)


def fp32_ieee(set_: bool = True) -> dict:
    """Every fp32 matmul / convolution of the conversion in IEEE arithmetic (TF32 off everywhere; the old
    hout.py's TF32 distorted the low layers' statistics). Sets (set_) and asserts; the record goes into the signature.
    Called again before the file is written (set_=False): a library that switched TF32 on mid-run is a hard error."""
    rec = set_ieee_fp32(set_=set_)
    if any(v != "ieee" for v in rec.values()):
        raise SystemExit(f"fp32 arithmetic is not IEEE: {rec}")
    return rec


def layer_set(layers: str | None, L: int) -> tuple[list, bool]:
    """--layers (e.g. '0-3,7') -> (the decoder layers this run rounds, partial = not every layer)"""
    if not layers:
        return list(range(L)), False
    sel = set()
    for part in layers.split(","):
        lo, _, hi = part.partition("-")
        sel.update(range(int(lo), int(hi or lo) + 1))
    if not sel or min(sel) < 0 or max(sel) >= L:
        raise SystemExit(f"--layers {layers}: decoder layers are 0-{L - 1}")
    todo = sorted(sel)
    return todo, todo != list(range(L))
