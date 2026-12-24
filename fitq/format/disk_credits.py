# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Destination space accounting for delete-as-written assembly."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import shutil

from fitq.format.header import HxFormatError


def backing_files(source, records):
    """Only the exact, local, complete backing files of this descriptor may be freed."""
    from fitq.format.writer import DiskPartRef, PrepackedRecord

    source = Path(source)
    refs = [part for rec in records if isinstance(rec, PrepackedRecord)
            for part in rec.parts.values() if isinstance(part, DiskPartRef)]
    sidecar = Path(str(source) + ".diskparts.json")
    if not refs and not sidecar.exists():
        return []
    paths = [Path(ref.path) for ref in refs]
    if (not refs or not sidecar.is_file() or sidecar.is_symlink()
            or sorted(json.loads(sidecar.read_bytes())) != sorted(p.name for p in paths)
            or len(set(paths)) != len(paths)):
        raise HxFormatError(f"{source}: missing or inconsistent disk part sidecar")
    for p, ref in zip(paths, refs):
        if (p.parent.resolve() != source.parent.resolve() or p.is_symlink() or not p.is_file()
                or not p.name.startswith(source.stem + ".") or not p.name.endswith(".bin")
                or ref.offset or p.stat().st_size != ref.nbytes):
            raise HxFormatError(f"{source}: invalid disk part {p}")
    return paths


def release_source(source, backing):
    from fitq.format.writer import plan_sidecar_path

    source = Path(source)
    for path in backing:
        path.unlink()
    for path in (plan_sidecar_path(source), Path(str(source) + ".meta.json"), Path(str(source) + ".diskparts.json")):
        path.unlink(missing_ok=True)
    source.unlink()


_PARALLEL_WAVE_MIN_HEADROOM_BYTES = 4 << 30


def disk_waves(writer, sources, names, deletable, resident, ram_cap, workers, *, scale_with_free: bool = False):
    """Admit at most one largest payload per mount and recheck actual free space after every wave.

    Headers have already been flushed. Keep space for padding, metadata, main
    records and all sources that cannot give space back to their destination.
    """
    mounts = {}
    devices = []
    reserved = Counter()
    for path, meta in zip(writer.shard_tmps, writer.shards_meta, strict=True):
        dev = path.stat().st_dev
        devices.append(dev)
        mounts[dev] = path.parent
        reserved[dev] += int(meta["bytes"])
    costs, permanent = [], []
    largest_reclaim = Counter()
    caps = Counter()
    for i, path in enumerate(sources):
        cost = Counter()
        for name in names[i]:
            cost[devices[writer.shard_map[name]]] += sum(writer.sizes[name].values())
        costs.append(cost)
        caps |= cost
        reclaim = Counter()
        if i in deletable:
            from fitq.format.writer import load_source

            path = Path(path)
            files = [path]
            if path.parent.name == "TABLE.parts" or Path(str(path) + ".diskparts.json").exists():
                files.extend(backing_files(path, load_source(path)))
            for file in files:
                stat = file.stat()
                if stat.st_nlink == 1:
                    reclaim[stat.st_dev] += getattr(stat, "st_blocks", 0) * 512
        reserved.subtract(cost)
        permanent.append(cost - reclaim)
        largest_reclaim |= cost & reclaim
    for dev in mounts:
        reserved[dev] += (16 << 20) + sum(c[dev] for c in permanent)
        if shutil.disk_usage(mounts[dev]).free < reserved[dev] + largest_reclaim[dev]:
            raise HxFormatError("insufficient destination space for low-disk assembly")

    start = 0
    while start < len(sources):
        available = {d: shutil.disk_usage(p).free - reserved[d] for d, p in mounts.items()}
        wave_caps = {
            d: (
                max(caps[d], min(available[d] // 2, max(1, int(workers)) * caps[d]))
                if (scale_with_free and available[d] >= _PARALLEL_WAVE_MIN_HEADROOM_BYTES)
                else caps[d]
            )
            for d in mounts
        }
        used, ram = Counter(), 0
        end = start
        while end < min(len(sources), start + workers):
            if end > start and ram_cap and ram + resident[end] > ram_cap:
                break
            need = used + costs[end]
            if any(n > wave_caps[d] or n > available[d] + permanent[end][d] for d, n in need.items()):
                break
            for d, n in permanent[end].items():
                available[d] += n
                reserved[d] -= n
            used = need
            ram += resident[end]
            end += 1
        if start == end:
            raise HxFormatError("insufficient destination space after low-disk source release")
        yield range(start, end)
        start = end
