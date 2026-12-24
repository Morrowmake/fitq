# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Private, restartable low-disk assembly. Only durable winning expert chunks may be released."""
from concurrent.futures import ThreadPoolExecutor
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
    check(enabled, "this work requires --low-disk-noresume")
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
        self.tables = {}
        self.shard_parts = {}
        self.adopted = {}
        self.sources = {}
        self.state = _read(self.path) if safe(self.path).exists() else {}
        self.ready = self.state.get("ready")

    def plan(self, w, path):
        from fitq.convert.runtime.direct_tables import DirectTable
        safe(path)
        check(path.parent in (self.work / "layers", self.work / "layers" / "TABLE.parts"),
              "source outside work directory")
        obj = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        records = obj["records"] if isinstance(obj, dict) else [obj]
        attrs, planned = [], []
        for r in records:
            if isinstance(r, DirectTable):
                check(path.parent == self.work / "layers" / "TABLE.parts" and r.sig == self.sig
                      and r.entry["role"] == "table" and re.fullmatch("[0-9a-f]{64}", r.sha)
                      and part_sizes(r.entry, version=FORMAT_VERSION_20) == r.sizes
                      and 0 < w.shard_bytes < sum(r.sizes.values()), "bad direct table descriptor")
                intent = _read(path.with_suffix(".direct"))
                check(intent["sig"] == self.sig and intent["token"] == r.token and intent["name"] == r.name
                      and intent["folder"] == str(self.folder.absolute()), "table ownership mismatch")
                self.tables[r.name] = r
                planned.append(w.plan_planned(r.name, r.entry, r.sizes, r.sha))
                attrs.append(r.name)
            elif isinstance(r, ChunkRecord):
                check(obj["low_disk_sig"] == self.sig and r.entry.get("role") == "experts"
                      and r.entry.get("kind") == "packed" and re.fullmatch("[0-9a-f]{64}", r.sha)
                      and part_sizes(r.entry, version=FORMAT_VERSION_20) == r.sizes, "bad chunk descriptor")
                source = _chunk_path(path, r.file)
                self.chunks.setdefault(source, []).append(r.name)
                planned.append(w.plan_planned(r.name, r.entry, r.sizes, r.sha))
                attrs.append(r.name)
            else:
                if isinstance(r, fmt.PrepackedRecord):
                    for part, ref in r.parts.items():
                        if isinstance(ref, fmt.DiskPartRef):
                            check(path.parent == self.work / "layers" / "TABLE.parts"
                                  and part in ("scale", "streams", "u8")
                                  and safe(ref.path).absolute() == path.with_suffix(f".{part}.bin").absolute()
                                  and ref.offset == 0 and Path(ref.path).stat().st_size == ref.nbytes,
                                  "invalid table backing")
                planned.append(w.plan(r))
                attrs.append(r.record_name if isinstance(r, fmt.PrepackedRecord) else getattr(r, "name", None))
        self.sources[path] = planned
        return attrs

    def put_inline(self, w, path):
        from fitq.convert.runtime.direct_tables import DirectTable
        names = []
        for r in fmt.load_source(path):
            if isinstance(r, DirectTable):
                check(self.tables[r.name] == r, "direct table changed")
                names.append(w.put_done(r.name))
                continue
            names.append(r.name if isinstance(r, ChunkRecord) else w.put(r))
        check(names == self.sources[path], "changed layer or table")

    def put_inline_many(self, w, paths, *, workers: int = 1):
        """Write inline (non-chunk) records across ``paths`` in parallel via ``os.pwrite`` when safe."""
        paths = list(paths)
        use_pwrite = (
            int(workers) > 1
            and len(paths) > 1
            and hasattr(os, "pwrite")
            and all(hasattr(sf, "fileno") for sf in w._shard_fs)
        )
        if not use_pwrite:
            for p in paths:
                self.put_inline(w, p)
            return
        from fitq.convert.runtime.direct_tables import DirectTable
        for sf in w._shard_fs:
            sf.flush()
        fds = [sf.fileno() for sf in w._shard_fs]

        def _write_one(path):
            names = []
            put_names = []
            for r in fmt.load_source(path):
                if isinstance(r, DirectTable):
                    check(self.tables[r.name] == r, "direct table changed")
                    names.append(r.name)
                    put_names.append(r.name)
                    continue
                if isinstance(r, ChunkRecord):
                    names.append(r.name)
                    continue
                if isinstance(r, fmt.PrepackedRecord):
                    sizes = fmt._check_prepacked_meta(r, w.names)
                    name = r.name
                    check(name in w.entries and r.entry == w.entries[name]
                          and sizes == w.sizes[name] and r.sha256 == w.hashes[name],
                          f"{name}: inline prepacked record mismatch")
                    fd = fds[w.shard_map[name]]
                    h = hashlib.sha256() if w.verify_prepacked else None
                    for part in sorted(r.parts):
                        fmt._write_part_to_fd(fd, w.offs[name][part], r.parts[part], h)
                    if h is not None:
                        check(h.hexdigest() == w.hashes[name], f"{name}: inline sha256 mismatch")
                    names.append(name)
                    put_names.append(name)
                    continue
                name, e, parts = fmt.encode_record(r, w.names)
                check(name in w.entries and e == w.entries[name]
                      and {p: parts[p].nbytes for p in parts} == w.sizes[name],
                      f"{name}: inline record metadata mismatch")
                fd = fds[w.shard_map[name]]
                h = hashlib.sha256()
                for part in sorted(parts):
                    b = memoryview(parts[part]).cast("B")
                    h.update(b)
                    fmt._pwrite_all(fd, b, w.offs[name][part])
                check(h.hexdigest() == w.hashes[name], f"{name}: inline sha256 mismatch")
                names.append(name)
                put_names.append(name)
            check(names == self.sources[path], "changed layer or table")
            return put_names

        nw = max(1, min(int(workers), len(paths)))
        with ThreadPoolExecutor(max_workers=nw, thread_name_prefix="fitq-ld-inline") as pool:
            done_lists = list(pool.map(_write_one, paths))
        for put_names in done_lists:
            for name in put_names:
                w.put_done(name)

    def start(self, w):
        plan = w._v2_plan
        def key(p):
            return str(p.relative_to(self.work))

        layout = dict(sig=self.sig, folder=str(self.folder.absolute()), meta=w._v2_meta,
                      sources=[(key(p), names) for p, names in self.sources.items()],
                      chunks=[(key(p), names) for p, names in self.chunks.items()],
                      tables={k: vars(v) for k, v in self.tables.items()},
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
        for name, i in w.shard_map.items():
            self.shard_parts.setdefault(i, {})[name] = [
                (w.offs[name][p], w.sizes[name][p]) for p in sorted(w.sizes[name])]
        for name, rec in self.tables.items():
            i = w.shard_map[name]
            check(w.offs[name] == rec.offsets and len(self.shard_parts[i]) == 1,
                  "direct table no longer occupies its planned singleton")
            self.adopted[w.shards_meta[i]["file"]] = rec.path(self.folder)
        w.shard_tmps = [self.temp(sm["file"]) for sm in w.shards_meta]
        w.tmp = self.temp(MANIFEST_NAME)
        if self.ready:
            check(self.state["count"] == len(self.chunks), "incomplete publication")
            self.publish(w)
            return
        fmt.check_no_checkpoint_overwrite(self.folder)
        for p, lay in zip(w.shard_tmps, plan["shard_layouts"], strict=True):
            check(not p.exists() or (p.is_file() and p.stat().st_nlink == 1), "unsafe temporary")
            if self.state["count"] == 0 and p not in self.adopted.values():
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
        return safe(self.adopted.get(name, self.folder / f".{self.token}.{name}.partial"))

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

    @staticmethod
    def _copy_chunk_single_pass(w, path, expected, fds):
        """Stream-verify and write one chunk in a single SHA-256 pass directly via ``os.pwrite``."""
        part = torch.load(safe(path), map_location="cpu", weights_only=False, mmap=True)
        try:
            written = []
            for r in part.get("records", ()) if isinstance(part, dict) else ():
                if not isinstance(r, fmt.PrepackedRecord):
                    continue
                check(w.names is not None and r.record_name == r.name, f"{path}: unexpected packed expert record")
                sizes = fmt._check_prepacked_meta(r, w.names)
                check(r.entry.get("kind") == "packed" and r.entry.get("role") == "experts",
                      f"{path}: invalid packed expert metadata")
                name = r.name
                check(name in w.entries and r.entry == w.entries[name]
                      and sizes == w.sizes[name] and r.sha256 == w.hashes[name],
                      f"{name}: chunk record differs from planned metadata")
                h = hashlib.sha256()
                if fds is not None:
                    fd = fds[w.shard_map[name]]
                    for pk in sorted(r.parts):
                        fmt._write_part_to_fd(fd, w.offs[name][pk], r.parts[pk], h)
                else:
                    f_dst = w._shard_fs[w.shard_map[name]]
                    for pk in sorted(r.parts):
                        fmt._write_part_to_file(f_dst, w.offs[name][pk], r.parts[pk], h)
                check(h.hexdigest() == w.hashes[name], f"{name}: chunk payload sha256 mismatch")
                written.append(name)
            check(sorted(written) == sorted(expected), "chunk contents changed")
            return written
        finally:
            del part

    @staticmethod
    def _chunk_batches(items, start, w, max_batch_bytes=None):
        """Partition uncommitted chunks into shard-boundary (or byte-capped) commit batches."""
        cap = (
            int(max_batch_bytes)
            if max_batch_bytes is not None
            else (int(w.shard_bytes) if int(getattr(w, "shard_bytes", 0) or 0) > 0 else (4 << 30))
        )
        sharded = int(getattr(w, "shard_bytes", 0) or 0) > 0
        batches = []
        i = start
        n = len(items)
        while i < n:
            _, names_0 = items[i]
            batch_shards = {w.shard_map[nm] for nm in names_0}
            batch_bytes = sum(sum(w.sizes[nm].values()) for nm in names_0)
            j = i + 1
            while j < n:
                _, names_j = items[j]
                next_shards = {w.shard_map[nm] for nm in names_j}
                next_bytes = sum(sum(w.sizes[nm].values()) for nm in names_j)
                if sharded:
                    if not next_shards.issubset(batch_shards):
                        break
                else:
                    if cap > 0 and batch_bytes + next_bytes > cap:
                        break
                batch_shards |= next_shards
                batch_bytes += next_bytes
                j += 1
            batches.append((i, j, sorted(batch_shards)))
            i = j
        return batches

    def transfer(self, w, *, workers: int = 1, max_batch_bytes: int | None = None):
        items = list(self.chunks.items())
        committed = int(self.state["count"])
        released = int(self.state.get("released", max(0, committed - 1)))
        # 1. Crash-recovery prefix: verify already-committed chunks on disk and finish any pending unlinks.
        recovery_parents = set()
        for i in range(committed):
            source, names = items[i]
            self.verify(w, names)
            for name in names:
                w.put_done(name)
            if safe(source).exists():
                if i < released:
                    raise HxFormatError(f"unexpected released source {source}")
                source.unlink()
                recovery_parents.add(source.parent)
        for parent in sorted(recovery_parents):
            sync(parent)

        # 2. Forward transfer: coalesce fsyncs & journal commits to per-shard boundaries and parallelize chunk copies.
        if committed >= len(items):
            return
        use_pwrite = hasattr(os, "pwrite") and all(hasattr(sf, "fileno") for sf in w._shard_fs)
        if use_pwrite:
            for sf in w._shard_fs:
                sf.flush()
            fds = [sf.fileno() for sf in w._shard_fs]
        else:
            fds = None

        for b_start, b_end, shard_idxs in self._chunk_batches(items, committed, w, max_batch_bytes=max_batch_bytes):
            batch = items[b_start:b_end]
            nw = max(1, min(int(workers), len(batch))) if use_pwrite else 1
            if nw > 1:
                with ThreadPoolExecutor(max_workers=nw, thread_name_prefix="fitq-ld-xfer") as pool:
                    written_lists = list(
                        pool.map(lambda item: self._copy_chunk_single_pass(w, item[0], item[1], fds), batch)
                    )
            else:
                written_lists = [self._copy_chunk_single_pass(w, src, nms, fds) for src, nms in batch]
            for written in written_lists:
                for name in written:
                    w.put_done(name)
            for idx in shard_idxs:
                f = w._shard_fs[idx]
                f.flush()
                os.fsync(f.fileno())
            self.state["released"] = b_start
            self.state["count"] = b_end
            _save(self.path, self.state)
            parents = set()
            for src, _ in batch:
                if safe(src).exists():
                    src.unlink()
                    parents.add(src.parent)
            for parent in sorted(parents):
                sync(parent)

    def hash_shard(self, w, i, *, workers: int = 1):
        """Validate the complete layout and every tensor in the final shard scan."""
        import mmap
        from fitq.format.hash_scan import hash_ranges
        pre = getattr(w, "_precomputed_shard_sha", None)
        if pre is not None and i in pre:
            parts_i = self.shard_parts.get(i) or {}
            if len(parts_i) == 1:
                sole_name = next(iter(parts_i))
                if sole_name in getattr(w, "_deferred_exact", ()) and isinstance(w.hashes.get(sole_name), str):
                    with safe(w.shard_tmps[i]).open("rb") as f:
                        self.check_layout(f, w._v2_plan["shard_layouts"][i])
                    return pre[i]
        with safe(w.shard_tmps[i]).open("rb") as f:
            self.check_layout(f, w._v2_plan["shard_layouts"][i])
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
                whole, tensors = hash_ranges(buf, self.shard_parts[i], workers=max(1, int(workers)))
        check(tensors and all(w.hashes[k] == d for k, d in tensors.items()), "shard tensor mismatch")
        return whole

    def publish(self, w):
        """Persist the final digests before the first rename. A restart checks both locations."""
        names = [s["file"] for s in w.shards_meta] + [w._v2_plan["index_name"], MANIFEST_NAME]
        recovering = bool(self.ready)
        if not recovering:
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
            if recovering or name == w._v2_plan["index_name"]:
                check(fmt._file_sha256_streaming(tmp if tmp.exists() else dst) == sha, f"publication mismatch {name}")
        check(not pending or not destinations[-1].exists(), "premature manifest")
        for tmp, dst in pending:
            os.replace(tmp, dst)
            sync(self.folder)
