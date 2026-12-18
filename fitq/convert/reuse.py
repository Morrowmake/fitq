# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Reuse of unchanged records at the write (convert --write-reuse INDEX; OFF by default, not a recipe or signature
input: the file is the same either way).

A record's bytes in the file are a pure function of the record (hxfile.encode_record) and of the writer's code. An
INDEX (format fitq-reuse/1) lists, for a finished reference file REF, every record of REF's work directory whose
encoding by THIS writer was checked equal to REF's stored record (header entry and tensor_sha256): name -> key, key =
sha256 over the writer version (the files that encode) and every encoded field of the record (class, scalar fields,
code dict, raw tensor bytes; `stats` excluded: not stored). At a write with --write-reuse, a record whose key equals
the index's for its name is not encoded: its header entry, part sizes and sha256 come from REF's header (pass 1) and
its part bytes are copied from REF's payload, hashed and checked against that sha256 (pass 2). Every other record is
encoded as without the option. The layout depends only on the entries and part sizes, so the file is byte-identical.

    python -m fitq.convert.reuse index --file REF/model.fitq --work REF_WORK --out INDEX.json [--procs N]

REF_WORK: the reference conversion's work directory (its layers/L###.pt, layers/MTP.pt and layers/TABLE.parts/*.pt;
the head / embedding / exact records are encoded as always). The index records REF's path and meta.signature; a
write refuses an index whose REF header no longer has that signature or whose writer version differs.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

FORMAT = "fitq-reuse/1"
PKG = Path(__file__).resolve().parents[1] / "format"
WRITER_FILES = ("container.py", "header.py", "safetensors_v2.py", "writer.py", "reader.py", "records.py", "tables.py", "codes.py")   # what encode_record's bytes depend on
COPY_CHUNK = 1 << 26


def writer_version() -> str:
    h = hashlib.sha256()
    for n in WRITER_FILES:
        h.update(n.encode() + b"\0" + (PKG / n).read_bytes() + b"\0")
    return h.hexdigest()


def _upd(h, v) -> None:
    if isinstance(v, torch.Tensor):
        t = v.detach().cpu().contiguous()
        h.update(f"T{t.dtype}{tuple(t.shape)}".encode())
        if t.numel():
            h.update(t.reshape(-1).view(torch.uint8).numpy())
    elif isinstance(v, dict):
        h.update(b"D" + json.dumps(v, sort_keys=True, separators=(",", ":"), default=str).encode())
    elif isinstance(v, (list, tuple)):
        h.update(f"L{len(v)}".encode())
        for x in v:
            _upd(h, x)
    elif v is None or isinstance(v, (str, int, float, bool)):
        h.update(f"S{type(v).__name__}:{v!r}".encode())
    else:
        import numpy as np
        if isinstance(v, np.ndarray):
            h.update(f"N{v.dtype}{v.shape}".encode() + np.ascontiguousarray(v).tobytes())
        else:
            raise TypeError(f"record field of type {type(v).__name__}: no reuse key")


def record_key(rec, wv: str | None = None) -> str:
    """sha256 over the writer version and every stored field of a record (dataclass; `stats` excluded)."""
    h = hashlib.sha256((wv or writer_version()).encode())
    h.update(f"{type(rec).__module__}.{type(rec).__qualname__}".encode())
    for f in dataclasses.fields(rec):
        if f.name == "stats":
            continue
        h.update(f"|{f.name}=".encode())
        _upd(h, getattr(rec, f.name))
    return h.hexdigest()


class ReuseIndex:
    """A loaded INDEX with its REF header: hit(name, key) -> (entry, part sizes, sha256, {part: REF offset}) or None;
    copy(name, fd, base, offs, sha) writes the record's parts from REF at the output's offsets (checked)."""

    def __init__(self, path):
        from fitq.format.container import PREFIX_BYTES, Names, header
        d = json.loads(Path(path).read_text())
        if d.get("format") != FORMAT:
            raise ValueError(f"{path}: format {d.get('format')!r}, not {FORMAT}")
        self.wv = writer_version()
        if d["writer"] != self.wv:
            raise ValueError(f"{path}: built for writer {d['writer'][:12]}, this writer is {self.wv[:12]} (rebuild the "
                             f"index: python -m fitq.convert.reuse index)")
        self.ref = Path(d["file"])
        H, hdr = header(self.ref)
        if hdr["meta"]["signature"] != d["signature"]:
            raise ValueError(f"{self.ref}: signature {hdr['meta']['signature'][:12]}, the index was built on "
                             f"{d['signature'][:12]}")
        from fitq.format.codes import snapshot_of
        from fitq.format.header import FORMAT_VERSION_20, read_safetensors_header, resolve_weights_path
        self.ref_path = resolve_weights_path(self.ref)
        self.base = PREFIX_BYTES + H
        self.version = int(hdr.get("version", 1))
        self.snapshot = snapshot_of(hdr["meta"])
        self.shards = hdr["meta"].get("shards") if isinstance(hdr["meta"].get("shards"), list) else None
        self.tensors, self.sha = hdr["tensors"], hdr["meta"]["tensor_sha256"]
        self.names = Names.of_meta(hdr["meta"])   # a write reuses only into a file of the same record names
        self.keys = d["records"]
        self._fd = None
        self._shard_fds: dict[int, int] = {}
        self._v2_part_locs: dict[str, dict[str, tuple[int, int]]] = {}
        if self.version >= FORMAT_VERSION_20 and self.shards:
            st_hdrs, doffs = [], []
            for sm in self.shards:
                sp = self.ref_path.parent / sm["file"]
                with open(sp, "rb") as sf:
                    doff, shdr, _ = read_safetensors_header(sf, sp.stat().st_size, str(sp))
                st_hdrs.append(shdr)
                doffs.append(doff)
            for tn, ent in self.tensors.items():
                si = int(ent["shard"])
                shdr, doff = st_hdrs[si], doffs[si]
                self._v2_part_locs[tn] = {
                    pn: (doff + int(shdr[st_nm]["data_offsets"][0]),
                         int(shdr[st_nm]["data_offsets"][1]) - int(shdr[st_nm]["data_offsets"][0]))
                    for pn, st_nm in ent["parts"].items()
                }
        self.hits = self.bytes = 0

    def hit(self, name: str, key: str):
        if self.keys.get(name) != key or name not in self.tensors:
            return None
        from fitq.format.container import FORMAT_VERSION_20, hydrate_entry
        raw = self.tensors[name]
        e = hydrate_entry(raw, version=self.version, snapshot=self.snapshot)
        if self.version >= FORMAT_VERSION_20:
            locs = self._v2_part_locs[name]
            return e, {p: nb for p, (_, nb) in locs.items()}, self.sha[name], {p: off for p, (off, _) in locs.items()}
        parts = raw["parts"]
        return e, {p: nb for p, (_, nb) in parts.items()}, self.sha[name], {p: off for p, (off, _) in parts.items()}

    def copy(self, name: str, fd: int, base: int, offs: dict, sha: str) -> None:
        from fitq.format.container import FORMAT_VERSION_20
        if self.shards is not None:
            si = int(self.tensors[name]["shard"])
            src_fd = self._shard_fds.get(si)
            if src_fd is None:
                src_fd = os.open(self.ref_path.parent / self.shards[si]["file"], os.O_RDONLY)
                self._shard_fds[si] = src_fd
            src_base = 0
        else:
            if self._fd is None:
                self._fd = os.open(self.ref_path, os.O_RDONLY)
            src_fd = self._fd
            src_base = self.base
        parts = self._v2_part_locs[name] if self.version >= FORMAT_VERSION_20 else self.tensors[name]["parts"]
        h = hashlib.sha256()
        for p in sorted(parts):
            src, nb = parts[p]
            done = 0
            while done < nb:
                b = os.pread(src_fd, min(COPY_CHUNK, nb - done), src_base + src + done)
                if not b:
                    raise ValueError(f"{self.ref}: short read in {name}/{p}")
                h.update(b)
                mv, off = memoryview(b), base + offs[p] + done
                while len(mv):
                    n = os.pwrite(fd, mv, off)
                    mv, off = mv[n:], off + n
                done += len(b)
        if h.hexdigest() != sha:
            raise ValueError(f"{name}: bytes copied from {self.ref} do not hash to its tensor_sha256")
        self.hits += 1
        self.bytes += sum(nb for _, nb in parts.values())


_LOADED: dict = {}


def load(path) -> ReuseIndex | None:
    """The index at `path` (once per process); None for None."""
    if path is None:
        return None
    k = str(Path(path).resolve())
    if k not in _LOADED:
        _LOADED[k] = ReuseIndex(k)
    return _LOADED[k]


# ------------------------------------------------------------------------------------------------ index tool
def work_sources(work: Path) -> list:
    lay = work / "layers"
    return sorted(lay.glob("L[0-9][0-9][0-9].pt")) + ([lay / "MTP.pt"] if (lay / "MTP.pt").exists() else []) + \
        sorted((lay / "TABLE.parts").glob("*.pt"))


def _index_source(args) -> tuple[dict, list]:
    path, ref, wv = args
    from fitq.format.container import Names, _parts_sha256, encode_record, header, hydrate_entry, load_source
    _, hdr = header(ref)
    from fitq.format.codes import set_snapshot, snapshot_of
    snap = snapshot_of(hdr["meta"])
    hdr_ver = int(hdr.get("version", 1))
    set_snapshot(snap)   # encode the work records as the reference file's snapshot (a spawned
    tens, sha = hdr["tensors"], hdr["meta"]["tensor_sha256"]   # process starts at 0.1)
    names = Names.of_meta(hdr["meta"])
    keys, missed = {}, []
    for rec in load_source(path):
        name, e, parts = encode_record(rec, names)
        raw_st = tens.get(name)
        sp = raw_st.get("parts", {}) if isinstance(raw_st, dict) else {}
        if name in tens:
            from fitq.format.container import FORMAT_VERSION_20, part_sizes as _part_sizes
            st = hydrate_entry(raw_st, version=hdr_ver, snapshot=snap)
            want_sz = (
                _part_sizes(raw_st, version=hdr_ver, snapshot=snap)
                if hdr_ver >= FORMAT_VERSION_20
                else {p: nb for p, (_, nb) in sp.items()}
            )
            if st == e and want_sz == {p: parts[p].nbytes for p in parts} and sha.get(name) == _parts_sha256(parts):
                keys[name] = record_key(rec, wv)
            else:
                missed.append(name)
        else:
            missed.append(name)
    return keys, missed


def build_index(ref, work, procs: int = 1, log=print) -> dict:
    from fitq.format.container import header
    ref, work = Path(ref).resolve(), Path(work)
    _, hdr = header(ref)
    wv = writer_version()
    srcs = work_sources(work)
    if not srcs:
        raise SystemExit(f"{work}: no layers/L###.pt, MTP.pt or TABLE.parts")
    t0 = time.time()
    jobs = [(str(s), str(ref), wv) for s in srcs]
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(procs) as pool:
            res = pool.map(_index_source, jobs, chunksize=1)
    else:
        res = [_index_source(j) for j in jobs]
    keys, missed = {}, []
    for k, m in res:
        keys.update(k)
        missed += m
    log(f"reuse index: {len(keys)} records of {ref} reproduced by this writer, {len(missed)} not "
        f"({time.time() - t0:.0f}s, {len(srcs)} sources)")
    return dict(format=FORMAT, writer=wv, file=str(ref), signature=hdr["meta"]["signature"],
                records=dict(sorted(keys.items())), not_reproduced=sorted(missed))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index", help="index of a finished file's work-directory records (checked by encoding)")
    i.add_argument("--file", required=True, help="REF model.fitq")
    i.add_argument("--work", required=True, help="REF's work directory")
    i.add_argument("--out", required=True, help="INDEX json")
    i.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    d = build_index(a.file, a.work, a.procs)
    tmp = Path(a.out).with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=0))
    os.replace(tmp, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
