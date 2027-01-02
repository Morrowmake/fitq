# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 2.0 quantization toolkit.

Core commands:
    fitq plan MODEL [args...]          Preview sizes and conversion times across bitrates (no GPU)
    fitq convert MODEL OUT [args...]   Quantize a Hugging Face model to FITQ 2.0 (alias: fitq quantize)
    fitq collect [PATHS...] [args...]  Collect & redact local coding-agent sessions for --personalize
    fitq heal ORIG QUANT [args...]     Optional +0 B post-quantization accuracy healing
    fitq verify DIR [args...]          Verify checksums, format integrity, and multi-GPU safety
    fitq eval ORIG QUANT [args...]     Measure accuracy (KL, top-1 match, perplexity) vs. original

Utilities:
    fitq probe [--json]                Inspect local GPUs, RAM, disk, and fast kernels
    fitq damage-scale [args...]        Optional Pass 0.5 multi-width forward-KL damage calibration
    fitq stats export|verify|info ...  Export or verify model calibration statistics repos
    fitq eval-compare A B [args...]    Paired statistical comparison of two fitq eval JSON reports
    fitq drafter SRC TARGET OUT        Convert a speculative drafter to FITQ 2.0
    fitq repair-exact PKG SOURCE OUT   Give a finished package its shipped FP8/FP4 exact tensors back
"""
from __future__ import annotations

import os
import runpy
import sys

# Ensure NumPy MADV_HUGEPAGE is disabled by default before any subcommand imports numpy (#48).
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")


def _dispatch_module(modname: str, argv: list[str]) -> int:
    old = sys.argv
    sys.argv = [modname, *argv]
    try:
        try:
            runpy.run_module(modname, run_name="__main__", alter_sys=True)
        except SystemExit as exc:
            code = exc.code
            if code is None:
                return 0
            if isinstance(code, int) and not isinstance(code, bool):
                return int(code)
            msg = str(code).strip()
            if msg:
                print(msg, file=sys.stderr)
            return 1
        return 0
    finally:
        sys.argv = old


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if args[0] in ("-V", "--version"):
        from fitq import __version__
        print(f"fitq {__version__}")
        return 0
    cmd, rest = args[0], args[1:]
    if cmd in ("convert", "quantize"):
        return _dispatch_module("fitq.quantize", rest)
    if cmd == "plan":
        return _dispatch_module("fitq.plan", rest)
    if cmd == "probe":
        return _dispatch_module("fitq.probe", rest)
    if cmd == "collect":
        return _dispatch_module("fitq.text.collect_cli", rest)
    if cmd == "verify":
        return _dispatch_module("fitq.verify", rest)
    if cmd == "heal":
        return _dispatch_module("fitq.heal.cli", rest)
    if cmd == "eval":
        return _dispatch_module("fitq.eval", rest)
    if cmd == "eval-compare":
        return _dispatch_module("fitq.eval_compare", rest)
    if cmd == "drafter":
        return _dispatch_module("fitq.convert.drafter", rest)
    if cmd == "repair-exact":
        return _dispatch_module("fitq.convert.repair_exact", rest)
    if cmd == "stats":
        return _dispatch_module("fitq.stats_repo", rest)
    if cmd == "damage-scale":
        return _dispatch_module("fitq.budget.damage_scale", rest)
    # Internal / advanced module dispatch aliases (intentionally omitted from top-level --help)
    if cmd == "patch-header":
        return _dispatch_module("fitq.format.patch_header", rest)
    if cmd == "hout":
        return _dispatch_module("fitq.convert.hout", rest)
    print(f"fitq: unknown subcommand {cmd!r}\n\n{__doc__.strip()}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
