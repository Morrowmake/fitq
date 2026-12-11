# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 bot.dev Labs (contributed to FITQ)
"""Prebuild the Apple Silicon Metal trellis encoder extensions for the active Python environment."""
from __future__ import annotations

import argparse

from . import METAL_KERNELS, build_dir, is_apple_silicon, kernel_hash, load_metal


def main(argv=None):
    ap = argparse.ArgumentParser(description="Prebuild FITQ Apple Silicon Metal encoder extensions")
    ap.add_argument(
        "--kernel",
        action="append",
        choices=sorted(METAL_KERNELS),
        default=None,
        help="Specific kernel(s) to build (default: all three Metal encoder extensions)",
    )
    args = ap.parse_args(argv)
    if not is_apple_silicon():
        raise SystemExit("Building the FITQ Metal extensions requires Apple Silicon macOS (Darwin arm64).")

    names = args.kernel if args.kernel else list(METAL_KERNELS)
    for name in names:
        load_metal(name)
        print(f"built {name} (metal): sha256 {kernel_hash(name)[:16]} -> {build_dir(name)}", flush=True)


if __name__ == "__main__":
    main()
