# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Encode oversized tables into unpublished singleton shard files under a table claim."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re

import torch

from fitq.convert.runtime import low_disk as ld
from fitq.format import codes as _codes, tables, writer as fmt
from fitq.format.codes import CodeChoice
from fitq.format.header import _code_fields, part_sizes, FORMAT_VERSION_20


@dataclass
class DirectTable:
    name: str
    entry: dict
    sizes: dict
    offsets: dict
    sha: str
    token: str
    sig: str

    def path(self, folder):
        ld.check(re.fullmatch("[0-9a-f]{32}", self.token), "invalid table token")
        return ld.safe(folder / f".{self.token}.table.partial")


def eligible(a, arch, name, directory, key):
    if not getattr(a, "low_disk", False) or any(getattr(a, k, False) for k in (
            "layers", "keep_work", "fingerprint", "stop_before_write", "record_to", "round_from")):
        return False
    target = round(float(getattr(a, "shard_gb", 0) or 0) * (1 << 30))
    if target <= 0:
        return False
    shape = arch.ck.shape(name)
    if len(shape) != 2:
        return False
    ld.check(re.fullmatch(r"[a-zA-Z0-9_.-]+", key) and key not in (".", ".."), "unsafe table key")
    data_key, row_b = tables.table_packed_row_bytes(int(shape[1]), a.table_choice)
    if int(shape[0]) * (2 + row_b) <= target:
        return False
    # Never take over an existing stripe generation. Completed .pt files stay
    # in the same claim list on all ranks and are skipped under the lock.
    return not any(ld.safe(directory / f"{key}.{suffix}").exists()
                   for suffix in ("stripes", "scale.bin", data_key + ".bin"))


def encode(path, folder, name, shape, choice, read_rows, ranges, names, device, *, snapshot=None):
    work = path.parents[2]
    ld.check(not ld.safe(path).exists(), "direct table already exists")
    sig = json.loads(ld.safe(work / "state.json").read_bytes())["sig"]
    ld.enable(work, sig)
    ld.safe(folder).mkdir(parents=True, exist_ok=True)
    ld.sync(folder.parent)
    rows, width = map(int, shape)
    data_key, row_bytes = tables.table_packed_row_bytes(width, choice)
    entry = dict(shape=[rows, width], layer=names.layer_of(name), role="table")
    if isinstance(choice, CodeChoice):
        entry.update(kind=tables.packed_row_kind(choice.bits_per_weight), **_code_fields(name, choice.describe())[1])
    else:
        entry.update(kind="int8row")
    sizes = part_sizes(entry, version=FORMAT_VERSION_20)
    ld.check(sizes == {"scale": rows * 2, data_key: rows * row_bytes}, "wrong table layout")
    eff_snap = snapshot or _codes.SNAPSHOT
    plan = fmt.plan_safetensors_shards({name: entry}, {name: sizes}, shard_bytes=1, snapshot=eff_snap)
    lay = plan["shard_layouts"][0]
    offsets = plan["offs"][name]
    intent = ld.safe(path.with_suffix(".direct"))
    identity = dict(sig=sig, folder=str(folder.absolute()), name=name, header=ld._sha(lay["header_prefix"]))
    if intent.exists():
        saved = ld._read(intent)
        token = saved.pop("token")
        ld.check(saved == identity, "changed direct table plan")
    else:
        token = os.urandom(16).hex()
        ld._save(intent, dict(identity, token=token))
    record = DirectTable(name, entry, sizes, offsets, "", token, sig)
    tmp = record.path(folder)
    if tmp.exists():
        # The claim is held and no committed descriptor exists. Re-encode
        # this generation from row zero even when a prior file looks complete.
        ld.check(tmp.is_file() and tmp.stat().st_nlink == 1 and not path.exists()
                 and not (work / "ranges.json").exists(), "cannot reclaim table temporary")
        tmp.unlink()
    with tmp.open("xb") as f:
        f.write(lay["header_prefix"])
        f.truncate(lay["total_bytes"])
    hashes = [hashlib.sha256(), hashlib.sha256()]
    cursor = 0
    for lo, hi in ranges:
        ld.check(lo == cursor and lo < hi <= rows, "wrong table coverage")
        written = tables.encode_table_stripe_to_files(
            name, shape, lo, hi, read_rows, choice, scale_path=tmp, data_path=tmp,
            device=device, stripe_hashes=hashes, offsets=(offsets["scale"], offsets[data_key]),
        )
        ld.check(written == ((hi-lo)*2, (hi-lo)*row_bytes), "short table write")
        cursor = hi
    ld.check(cursor == rows, "missing table rows")
    ld.sync(folder)
    digest = hashlib.sha256()
    with tmp.open("rb") as f:
        ld.Journal.check_layout(f, lay)
    for part, expected in zip(("scale", data_key), hashes, strict=True):
        h = hashlib.sha256()
        ref = fmt.DiskPartRef(str(tmp), sizes[part], offsets[part])
        for block in fmt._iter_disk_part_chunks(ref):
            digest.update(block)
            h.update(block)
        ld.check(h.digest() == expected.digest(), "table write mismatch")
    record.sha = digest.hexdigest()
    ld.durable(path, lambda f: torch.save(record, f))
