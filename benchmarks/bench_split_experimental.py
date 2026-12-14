# SPDX-License-Identifier: Apache-2.0
"""Compare experimental 64-step split CUDA encoders on SM120.

Run from a checkout with the CUDA extras installed:
    python benchmarks/bench_split_experimental.py --qmode 2 --bits 3 --input tiles.pt
    python benchmarks/bench_split_experimental.py --qmode 3 --bits 2 --batch 512 --seed 0
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter


UNITS = {
    (2, 2): 0.16897252202033997,
    (2, 3): 0.15669238567352295,
    (3, 2): 0.1328258514404297,
    (3, 3): 0.11967027932405472,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qmode", type=int, choices=(2, 3), default=2)
    parser.add_argument("--bits", type=int, choices=(2, 3), default=2)
    parser.add_argument("--keep", type=int, default=2048)
    parser.add_argument("--unit", type=float, help="override the default for this (qmode, bits) pair")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="torch.save tensor of shape [B, 64, 4]")
    source.add_argument("--batch", type=int, default=512, help="number of standard normal tiles (default 512)")
    parser.add_argument("--seed", type=int, default=0, help="CPU generator seed for standard normal tiles")
    args = parser.parse_args()
    unit = UNITS[args.qmode, args.bits] if args.unit is None else args.unit
    if not math.isfinite(unit) or unit <= 0 or args.batch <= 0 or args.keep <= 0:
        parser.error("unit, batch and keep must be finite and positive")

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from fitq.convert.enc.split_experimental import decode_states, encode_tiles

    if args.input:
        x = torch.load(args.input, map_location="cpu", weights_only=True)
        if not isinstance(x, torch.Tensor) or x.ndim != 3 or x.shape[1:] != (64, 4) or not x.shape[0]:
            parser.error("expected a nonempty tensor of shape [B, 64, 4]")
        if not x.is_floating_point():
            parser.error("expected floating point input")
        x = x.float().contiguous()
    else:
        x = torch.randn(args.batch, 64, 4, generator=torch.Generator().manual_seed(args.seed),
                        device="cpu", dtype=torch.float32)
    if not torch.isfinite(x).all():
        parser.error("input contains non-finite values")
    digest = hashlib.sha256(x.detach().numpy()).hexdigest()
    x = x.cuda()
    code = dict(qmode=args.qmode, bits=args.bits, unit=unit)

    def encode(arm):
        return encode_tiles(x, **code, keep=args.keep, cuda_baseline=arm == "baseline")

    def run_pair(order):
        states, times = {}, {}
        for arm in order:
            torch.cuda.synchronize()
            start = perf_counter()
            states[arm] = encode(arm)
            torch.cuda.synchronize()
            times[arm] = (perf_counter() - start) * 1000
        # Compare the raw fp32 words so that even the sign of zero must match.
        decoded = [decode_states(states[arm], **code).contiguous().view(torch.int32) for arm in order]
        if not torch.equal(states["baseline"], states["tuned"]):
            raise RuntimeError("CUDA state sequences differ")
        if not torch.equal(*decoded):
            raise RuntimeError("decoded outputs differ bitwise")
        return times

    arms = ("baseline", "tuned")
    with torch.no_grad():
        for arm in reversed(arms):
            encode(arm)
        pairs = [run_pair(order) for order in (arms, arms[::-1], arms)]
    print(json.dumps({
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
        **code, "keep": args.keep, "batch": len(x), "input_fp32_sha256": digest,
        "input": args.input.name if args.input else "standard_normal",
        "seed": None if args.input else args.seed,
        "states_bitwise_equal": True, "decoded_bitwise_equal": True,
        "encode_wall_ms": pairs,
        "median_ms": {arm: median(p[arm] for p in pairs) for arm in arms},
        "paired_median_speedup": median(p["baseline"] / p["tuned"] for p in pairs),
    }, indent=2))


if __name__ == "__main__":
    main()
