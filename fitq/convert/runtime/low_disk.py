# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Private, restartable low-disk assembly. Only durable winning expert chunks may be released."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import torch

from fitq.format import writer as fmt
from fitq.format.header import HxFormatError, MANIFEST_NAME, part_sizes, FORMAT_VERSION_20
from fitq.format.records import SignVector


def check(condition, message):
    if not condition:
        raise HxFormatError(f"low-disk assembly: {message}")


def safe(path):
    path = Path(path)
    check(".." not in path.parts and not any(p.is_symlink() for p in (path, *path.parents)),
          f"unsafe path {path}")
    return path


def sync(path):
    fd = os.open(safe(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable(path, write):
    safe(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            write(f)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, path)
            sync(path.parent)
        finally:
            tmp.unlink(missing_ok=True)


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _save(path, doc):
    payload = _json(doc)
    durable(path, lambda f: f.write(_sha(payload).encode() + b"\n" + payload))


def _read(path):
    digest, payload = safe(path).read_bytes().split(b"\n", 1)
    check(_sha(payload).encode() == digest, "journal checksum mismatch")
    return json.loads(payload)


def enable(work, sig):
    p = safe(work / "low_disk.json")
    if not p.exists():
        _save(p, {"version": 1, "sig": sig})
    check(_read(p) == {"version": 1, "sig": sig}, "work signature changed")


def active(work, sig, enabled):
    p = work / "low_disk.json"
    if not p.exists() and not p.is_symlink():
        check(not (work / "ranges.json").exists(), "missing work identity")
        return False
    check(enabled, "this work requires --low-disk")
    enable(work, sig)
    return True


@dataclass
class ChunkRecord:
    file: str
    name: str
    entry: dict
    sizes: dict
    sha: str


def _chunk_path(layer, filename):
    check(re.fullmatch(r"L[0-9]{3,}\.pt", layer.name) and re.fullmatch(r"e[0-9]{4,}\.pt", filename),
          "invalid expert reference")
    return safe(layer.with_suffix(".parts") / filename)


def save_layer(path, records, stats, names, sig):
    """Replace only complete packed expert sets. Dense records and signs stay inline."""
    wanted = {r.name: r for r in records if isinstance(r, fmt.PrepackedRecord)
              and r.entry.get("role") == "experts" and r.entry.get("kind") == "packed"}
    if not wanted or any((r.entry.get("role") == "experts" and r.name not in wanted)
                         if isinstance(r, fmt.PrepackedRecord) else getattr(r, "role", None) == "experts"
                         for r in records):
        return set()
    parts = safe(path.with_suffix(".parts"))
    refs, keep = {}, set()
    for source in sorted(parts.glob("e[0-9]*.pt")):
        _chunk_path(path, source.name)
        part = fmt.load_layer_part(source, names, mapped=True)
        if part.get("orig"):
            return set()
        count = 0
        for r in part["records"]:
            if isinstance(r, SignVector):
                continue
            if not isinstance(r, fmt.PrepackedRecord) or r.name not in wanted:
                return set()
            target = wanted[r.name]
            check(r.name not in refs and r.sha256 == target.sha256 and r.entry == target.entry,
                  f"duplicate or conflicting winning chunk {source}")
            refs[r.name] = ChunkRecord(source.name, r.name, r.entry, fmt._check_prepacked_meta(r, names), r.sha256)
            count += 1
        if not count:
            return set()
        del part, r
        sync(source)
        keep.add(source)
    if refs.keys() != wanted.keys():
        return set()
    sync(parts)
    sync(path.parent)
    enable(path.parent.parent, sig)
    packed = [fmt.pack_record(r, names) for r in records]
    check(len({r.name for r in packed}) == len(packed), "duplicate layer record")
    descriptor = dict(low_disk_sig=sig, stats=stats, records=[refs.get(r.name, r) for r in packed])
    durable(path, lambda f: torch.save(descriptor, f))
    fmt.write_plan_sidecar(path, packed, names)
    return keep


def publishing(work, folder):
    path = work / "ranges.json"
    if not path.exists():
        return False
    doc = _read(path)
    return bool(doc.get("ready") and doc.get("folder") == str(folder.absolute()))


class Journal:
    """Commit a prefix of the immutable chunk plan. Never truncate a committed shard."""

    def __init__(self, work, folder, sig):
        self.work, self.folder, self.sig = safe(work), safe(folder), sig
        self.path = work / "ranges.json"
        self.chunks = {}
        self.sources = {}
        self.state = _read(self.path) if safe(self.path).exists() else {}
        self.ready = self.state.get("ready")

    def plan(self, w, path):
        safe(path)
        obj = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        records = obj["records"] if isinstance(obj, dict) else [obj]
        attrs, planned = [], []
        for r in records:
            if isinstance(r, ChunkRecord):
                check(obj["low_disk_sig"] == self.sig and r.entry.get("role") == "experts"
                      and r.entry.get("kind") == "packed" and re.fullmatch("[0-9a-f]{64}", r.sha)
                      and part_sizes(r.entry, version=FORMAT_VERSION_20) == r.sizes, "bad chunk descriptor")
                source = _chunk_path(path, r.file)
                self.chunks.setdefault(source, []).append(r.name)
                planned.append(w.plan_planned(r.name, r.entry, r.sizes, r.sha))
                attrs.append(r.name)
            else:
                planned.append(w.plan(r))
                attrs.append(r.record_name if isinstance(r, fmt.PrepackedRecord) else getattr(r, "name", None))
        self.sources[path] = planned
        return attrs

    def put_inline(self, w, path):
        names = []
        for r in fmt.load_source(path):
            names.append(r.name if isinstance(r, ChunkRecord) else w.put(r))
        check(names == self.sources[path], "changed layer or table")

    def start(self, w):
        plan = w._v2_plan
        def key(p):
            return str(p.relative_to(self.work))

        layout = dict(sig=self.sig, folder=str(self.folder.absolute()), meta=w._v2_meta,
                      sources=[(key(p), names) for p, names in self.sources.items()],
                      chunks=[(key(p), names) for p, names in self.chunks.items()],
                      entries=w.entries, offsets=w.offs, sizes=w.sizes, hashes=w.hashes,
                      shards=w.shards_meta, mapping=w.shard_map, index=_sha(plan["index_bytes"]),
                      headers=[_sha(s["header_prefix"]) for s in plan["shard_layouts"]])
        data = _json(layout)
        spec = safe(self.work / "ranges.plan")
        if self.state:
            check(self.state["plan"] == _sha(data) == fmt._file_sha256_streaming(spec),
                  "layout, signature or sources changed")
        else:
            fmt.check_no_checkpoint_overwrite(self.folder)
            durable(spec, lambda f: f.write(data))
            self.state = dict(plan=_sha(data), count=0, folder=layout["folder"], token=os.urandom(16).hex())
            _save(self.path, self.state)
        check(type(self.state["count"]) is int and 0 <= self.state["count"] <= len(self.chunks)
              and re.fullmatch("[0-9a-f]{32}", self.state["token"]), "invalid range prefix")
        for source in list(self.chunks)[self.state["count"]:]:
            check(safe(source).is_file(), f"missing uncommitted source {source.name}")
        self.token = self.state["token"]
        w.shard_tmps = [self.temp(sm["file"]) for sm in w.shards_meta]
        w.tmp = self.temp(MANIFEST_NAME)
        if self.ready:
            check(self.state["count"] == len(self.chunks), "incomplete publication")
            self.publish(w)
            return
        fmt.check_no_checkpoint_overwrite(self.folder)
        for p, lay in zip(w.shard_tmps, plan["shard_layouts"], strict=True):
            check(not p.exists() or (p.is_file() and p.stat().st_nlink == 1), "unsafe temporary")
            if self.state["count"] == 0:
                with p.open("wb") as f:
                    f.write(lay["header_prefix"])
                    f.truncate(lay["total_bytes"])
                    f.flush()
                    os.fsync(f.fileno())
            f = p.open("r+b")
            w._shard_fs.append(f)
            self.check_layout(f, lay)
        sync(self.folder)

    def temp(self, name):
        check(Path(name).name == name, "invalid shard filename")
        return safe(self.folder / f".{self.token}.{name}.partial")

    @staticmethod
    def check_layout(f, lay):
        header = lay["header_prefix"]
        f.seek(0)
        check(os.fstat(f.fileno()).st_size == lay["total_bytes"] and f.read(len(header)) == header,
              "wrong shard extent or header")
        for lo, hi, _ in lay["pad_spans"]:
            f.seek(lo)
            check(f.read(hi-lo) == bytes(hi-lo), "corrupt padding")

    @staticmethod
    def verify(w, names):
        for name in names:
            f = w._shard_fs[w.shard_map[name]]
            h = hashlib.sha256()
            for part, size in sorted(w.sizes[name].items()):
                f.seek(w.offs[name][part])
                while size:
                    b = f.read(min(size, 4 << 20))
                    check(b, "truncated committed range")
                    h.update(b)
                    size -= len(b)
            check(h.hexdigest() == w.hashes[name], f"corrupt committed range {name}")

    @staticmethod
    def copy_chunk(w, path, expected):
        part = fmt.load_layer_part(safe(path), w.names, mapped=True)
        names = [w.put(r) for r in part["records"] if isinstance(r, fmt.PrepackedRecord)]
        check(sorted(names) == sorted(expected), "chunk contents changed")

    def transfer(self, w):
        for i, (source, names) in enumerate(self.chunks.items()):
            if i < self.state["count"]:
                self.verify(w, names)
                for name in names:
                    w.put_done(name)
            else:
                self.copy_chunk(w, source, names)
                for idx in {w.shard_map[n] for n in names}:
                    f = w._shard_fs[idx]
                    f.flush()
                    os.fsync(f.fileno())
                self.verify(w, names)
                self.state["count"] = i + 1
                _save(self.path, self.state)
            if safe(source).exists():
                if i < self.state["count"] - 1:
                    raise HxFormatError(f"unexpected released source {source}")
                source.unlink()
                sync(source.parent)

    def publish(self, w):
        """Persist the final digests before the first rename. A restart checks both locations."""
        names = [s["file"] for s in w.shards_meta] + [w._v2_plan["index_name"], MANIFEST_NAME]
        if not self.ready:
            sync(self.folder)
            self.ready = [s["sha256"] for s in w.shards_meta] + [
                _sha(w._v2_plan["index_bytes"]), fmt._file_sha256_streaming(w.tmp)]
            self.state["ready"] = self.ready
            _save(self.path, self.state)
        destinations = [safe(self.folder / n) for n in names]
        check(not set(fmt.find_existing_checkpoint_files(self.folder)).difference(destinations), "unexpected output")
        pending = []
        for name, dst, sha in zip(names, destinations, self.ready, strict=True):
            tmp = self.temp(name)
            check(dst.exists() != tmp.exists(), f"missing or conflicting output {name}")
            if tmp.exists():
                pending.append((tmp, dst))
            check(fmt._file_sha256_streaming(tmp if tmp.exists() else dst) == sha, f"publication mismatch {name}")
        check(not pending or not destinations[-1].exists(), "premature manifest")
        for tmp, dst in pending:
            os.replace(tmp, dst)
            sync(self.folder)
