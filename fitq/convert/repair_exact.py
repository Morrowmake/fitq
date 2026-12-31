# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""fitq repair-exact PACKAGE SOURCE OUT: give a finished FITQ 2.0 folder its shipped FP8 / FP4 exact tensors back.

Earlier releases stored block-scaled source weights that stay ``exact`` as BF16 values, 2 to 4 times their shipped size.
This replaces them by the shipped bytes and scales (FORMAT.md 1.3.1) without converting the model again. A tensor is
replaced only if its source values, rounded to the stored dtype, are the stored bytes exactly; one that differs stops the
run. Only the shards that hold such tensors are written; every other file is linked, or copied to another disk."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch

from fitq.format import block_float
from fitq.format.header import MANIFEST_NAME, HxFormatError, _as_bytes, header10_text, index_name_for_shards, part_sizes
from fitq.format.reader import HxFile
from fitq.format.safetensors_v2 import build_safetensors_index, plan_safetensors_shards, safetensors_part_map_for_entry
from fitq.format.writer import _file_sha256_streaming


class RepairError(ValueError):
    """The package cannot be repaired from this source."""


def _new_records(pkg: HxFile, name: str, src, shipped: dict) -> list[tuple[str, dict, np.ndarray]]:
    """[(name, manifest entry, bytes)] of the weight and its scale, in the shard of the tensor they replace."""
    old, out = pkg.tensors[name], []
    for r in block_float.records(src, old["role"], shipped, stream=False):
        e = {k: old[k] for k in ("kind", "layer", "role", "shard")} | {"shape": list(r.tensor.shape), "dtype": r.dtype}
        if r.block_float is not None:
            e["block_float"] = r.block_float
        out.append((r.name, e | {"parts": safetensors_part_map_for_entry(r.name, e)}, _as_bytes(r.tensor)))
    return out


def _same_values(pkg: HxFile, name: str, records: list) -> bool:
    """Whether the values of the new records, rounded to the stored dtype, are the stored bytes."""
    stored, at = pkg._raw(name, "data"), 0
    (_, e, data), (_, s, scale) = records
    for _, rows in block_float.row_blocks(name, e, s, data, scale):
        t = torch.from_numpy(rows)
        b = _as_bytes(t.to(torch.bfloat16) if pkg.tensors[name]["dtype"] == "BF16" else t)
        if not np.array_equal(stored[at:at + b.size], b):
            return False
        at += b.size
    return at == stored.size


def find(pkg: HxFile, ck) -> dict[str, tuple]:
    """{tensor: (its source, ``block_float`` value)} of every exact tensor larger than its block-scaled source."""
    out, differ = {}, []
    for name, e in sorted(pkg.tensors.items()):
        src = ck.blockfp(name) if e["kind"] == "exact" and e["dtype"] in ("BF16", "F32") else None
        if src is None or list(src.shape) != e["shape"] or (shipped := block_float.shipped(src)) is None:
            continue
        records = _new_records(pkg, name, src, shipped)
        if sum(b.nbytes for *_, b in records) >= part_sizes(e)["data"]:
            continue
        if _same_values(pkg, name, records):
            out[name] = (src, shipped)
        else:
            differ.append(name)
    if differ:
        raise RepairError(f"{len(differ)} tensor(s) are not the source's values, first {differ[0]}: this package was "
                          f"not converted from this source; nothing was written")
    return out


def _place(src: Path, dst: Path) -> None:
    src = src.resolve()   # a Hub cache snapshot holds links
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _write_shard(path: Path, layout: dict, offs: dict, parts) -> str:
    with open(path, "wb") as f:
        f.truncate(layout["total_bytes"])
        f.write(layout["header_prefix"])
        for name, part, data in parts:
            f.seek(offs[name][part])
            f.write(memoryview(data))
        f.flush()
        os.fsync(f.fileno())
    return _file_sha256_streaming(path)


def repair(package: Path | str, source: Path | str, out: Path | str, *, dry_run: bool = False, log=print) -> dict:
    """Write the repaired package to ``out`` (a new folder); returns the changed files and sizes."""
    from fitq.convert.ckpt import Checkpoint
    from fitq.verify import verify_target

    out = Path(out)
    if out.exists() or out.is_symlink():
        raise RepairError(f"{out}: exists; the repaired package goes to a new folder")
    log(f"opening {package}")
    with HxFile(package) as pkg, ExitStack() as cleanup:
        folder, meta = pkg.folder, dict(pkg.header["meta"])
        if out.resolve().is_relative_to(folder.resolve()):
            raise RepairError(f"{out}: choose an output folder outside the input package")
        found = find(pkg, Checkpoint(source))
        entries = {n: dict(e) for n, e in pkg.tensors.items()}
        hashes, shards = dict(meta["tensor_sha256"]), [dict(s) for s in meta["shards"]]
        owner, after = {}, 0   # new record -> the tensor it comes from
        for name, (src, shipped) in found.items():
            for n, e, data in _new_records(pkg, name, src, shipped):
                if n in entries and n != name:
                    raise RepairError(f"{n}: the package already has a tensor with the name of this scale")
                owner[n], entries[n], hashes[n] = name, e, hashlib.sha256(data).hexdigest()
                after += data.nbytes
        before = sum(part_sizes(pkg.tensors[n])["data"] for n in found)

        def payload_of(n: str, part: str) -> np.ndarray:
            if n not in owner:
                return pkg._raw(n, part)
            return next(b for m, _, b in _new_records(pkg, owner[n], *found[owner[n]]) if m == n)

        res = {"tensors": len(found), "bytes_before": before, "bytes_after": after, "files": [],
               "weights_sha256_before": meta["weights_sha256"]}
        log(f"{len(found)} exact tensor(s) are larger than shipped: {before / 1e9:.2f} GB -> {after / 1e9:.2f} GB")
        if dry_run or not found:
            return res
        # Only remove a directory created by this run. Publish its child with normal folder permissions.
        out.parent.mkdir(parents=True, exist_ok=True)
        scratch = Path(cleanup.enter_context(tempfile.TemporaryDirectory(dir=out.parent, prefix=".fitq-repair-")))
        stage = scratch / "package"
        stage.mkdir()
        for i in sorted({entries[n]["shard"] for n in found}):
            mine = {n: e for n, e in entries.items() if e["shard"] == i}
            sizes = {n: part_sizes(e, snapshot=pkg.snapshot) for n, e in mine.items()}
            plan = plan_safetensors_shards(mine, sizes, snapshot=pkg.snapshot)
            layout = plan["shard_layouts"][0]
            data = ((n, p, payload_of(n, p)) for n in sorted(mine) for p in sorted(sizes[n]))
            sha = _write_shard(stage / shards[i]["file"], layout, plan["offs"], data)
            shards[i].update(bytes=layout["total_bytes"], data_offset=layout["data_offset"], sha256=sha)
            res["files"].append(shards[i]["file"])
        weight_map = {st: shards[e["shard"]]["file"] for e in entries.values() for st in e["parts"].values()}
        payload = sum(sum(part_sizes(e, snapshot=pkg.snapshot).values()) for e in entries.values())
        meta = {k: v for k, v in meta.items() if k not in ("signature", "weights_sha256")}
        meta = block_float.with_feature({**meta, "shards": shards, "tensor_sha256": hashes}, entries)
        index = index_name_for_shards(shards)
        (stage / index).write_bytes(build_safetensors_index(weight_map, payload, snapshot=pkg.snapshot))
        (stage / MANIFEST_NAME).write_bytes(header10_text(meta, entries))
        res["files"] += [index, MANIFEST_NAME]
        for d, dirs, files in os.walk(folder, followlinks=True):
            if Path(d).is_symlink() and scratch.resolve().is_relative_to(Path(d).resolve()):
                raise RepairError(f"{d}: package link leads to the repair staging folder")
            to = stage / Path(d).relative_to(folder)
            to.mkdir(exist_ok=True)
            if to == stage:   # .cache: the Hub client's download records of the old files
                dirs[:] = [n for n in dirs if n != ".cache"]
                files = [n for n in files if n != MANIFEST_NAME + ".sha256"]
            for n in files:
                if not (to / n).exists():
                    _place(Path(d) / n, to / n)
        log("verifying the repaired package")
        had_sidecar = (folder / (MANIFEST_NAME + ".sha256")).is_file()
        res["weights_sha256"] = verify_target(stage, write_sha256=had_sidecar)["weights_sha256"]
        if had_sidecar:
            res["files"].append(MANIFEST_NAME + ".sha256")
        os.replace(stage, out)
        return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fitq repair-exact", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("package", type=Path, help="finished FITQ 2.0 folder")
    p.add_argument("source", type=Path, help="the checkpoint it was converted from (local folder)")
    p.add_argument("out", type=Path, help="new folder for the repaired package")
    p.add_argument("--dry-run", action="store_true", help="compare and report the sizes, write nothing")
    a = p.parse_args(argv)
    from fitq.format.blockfp import BlockFPError
    from fitq.verify import VerifyError
    try:
        res = repair(a.package, a.source, a.out, dry_run=a.dry_run, log=lambda m: print(f"[fitq repair-exact] {m}", file=sys.stderr))
    except (RepairError, HxFormatError, BlockFPError, VerifyError, OSError) as e:
        print(f"fitq repair-exact: {e}", file=sys.stderr)
        return 1
    print(json.dumps(res, indent=2))
    if "weights_sha256" in res:
        print("[fitq repair-exact] weights_sha256 changed: a drafter pinned to the old one (fitq drafter "
              "--pin-target-weights) needs a new pairing", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
