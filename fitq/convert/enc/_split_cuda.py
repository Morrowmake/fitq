# SPDX-License-Identifier: Apache-2.0
"""Lazy SM120 build for the experimental split encoder, outside converter dispatch."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path


@lru_cache(maxsize=1)
def load():
    import torch
    from torch.utils.cpp_extension import load as compile_extension

    if torch.version.hip or not torch.version.cuda:
        raise RuntimeError("Experimental split search requires NVIDIA CUDA")
    source = Path(__file__).with_name("split_experimental.cu")
    # Include the header in the module identity even within a long-lived interpreter.
    digest = sha256(source.read_bytes() + source.with_name("split_fast.cuh").read_bytes())
    return compile_extension(
        name="fitq_split_sm120_" + digest.hexdigest()[:16],
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "-arch=sm_120", "--expt-relaxed-constexpr", "-Xptxas=-v"],
    )
