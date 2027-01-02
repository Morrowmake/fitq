#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the standalone PyTorch CUDA extension (`fitq2_sm80.so`) against `../../include`."""
from __future__ import annotations

import glob
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
CORE_INCLUDE = HERE.parents[1] / "include"
CSRC_DIR = HERE / "csrc"
BUILD_DIR = HERE / "build"


def main() -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    sources = sorted(glob.glob(str(CSRC_DIR / "*.cu"))) + [str(CSRC_DIR / "fitq2_bind.cpp")]
    ptxas_v = os.environ.get("PTXAS_VERBOSE", "0") == "1"
    cuda_arch = os.environ.get("FITQ2_CUDA_ARCH", "80")
    cuda_flags = [
        "-O3",
        "-std=c++20",
        "-gencode",
        f"arch=compute_{cuda_arch},code=sm_{cuda_arch}",
        "-lineinfo",
    ]
    # Normative IEEE-754 arithmetic: never pass --use_fast_math.
    if ptxas_v:
        cuda_flags += ["-Xptxas", "-v"]

    t0 = time.time()
    ext = load(
        name="fitq2_sm80",
        sources=sources,
        extra_include_paths=[str(CSRC_DIR), str(CORE_INCLUDE)],
        build_directory=str(BUILD_DIR),
        verbose=ptxas_v,
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=cuda_flags,
    )
    assert ext.abi_version() == 1, f"unexpected abi_version={ext.abi_version()}"
    print(
        f"BUILD_OK {time.time() - t0:.1f}s py={sys.version.split()[0]} "
        f"torch={torch.__version__} abi={ext.abi_version()} codes={len(ext.codes_info())}"
    )


if __name__ == "__main__":
    main()
