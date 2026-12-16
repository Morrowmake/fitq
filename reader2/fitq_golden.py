#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""The fitq-golden/1 expectations format (vectors/README.md): per-kind keys, value spelling, --check, --vectors."""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys

import numpy as np

GOLDEN_FORMAT = "fitq-golden/1"
GOLDEN_KEYS = {
    "packed": {"kind", "shape", "rotated_f32_sha256", "first16_rotated", "orig_f32_sha256", "first16_orig",
               "orig_f32_b64"},
    "table": {"kind", "code", "shape", "values_f32_sha256", "first16"},
    "exact": {"kind", "dtype", "shape", "raw_sha256"},
    "signs": {"kind", "n", "block", "neg_sha256", "first16_neg"},
}
ORIG_KEYS = ("orig_f32_sha256", "first16_orig", "orig_f32_b64")


def golden_class(kind: str) -> str:
    return {"plain8": "packed", "int8row": "table", "packedrow": "table"}.get(kind, kind)


def jnum(x):
    x = float(x)
    if math.isnan(x):
        return "nan"
    return ("inf" if x > 0 else "-inf") if math.isinf(x) else x


def _f32(vals) -> np.ndarray:
    v = [{"nan": math.nan, "inf": math.inf, "-inf": -math.inf}[x] if isinstance(x, str) else x for x in vals]
    return np.array(v, dtype=np.float32)


def _same_bits(a, b) -> bool:
    a, b = _f32(a), _f32(b)
    return a.shape == b.shape and bool(np.all((a.view("<u4") == b.view("<u4")) | (np.isnan(a) & np.isnan(b))))


def rowwise_ok(a, ref) -> tuple:
    """FORMAT.md §7.4 original-basis rule: for every row r (last axis), max_j |a - ref| <= 2^-22 * max_j |ref[r, j]|;
    an all-zero reference row must match exactly. Returns (ok, margin), margin = max over rows of
    max|a - ref| / (2^-22 * max|ref row|) (ok iff margin <= 1; inf on shape mismatch, NaN or a zero-row miss)."""
    a = np.asarray(a, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if a.shape != r.shape or a.ndim == 0:
        return False, math.inf
    a, r = a.reshape(-1, a.shape[-1]), r.reshape(-1, r.shape[-1])
    if not (np.isfinite(a).all() and np.isfinite(r).all()):
        return False, math.inf
    d, m = np.abs(a - r).max(axis=1, initial=0.0), np.abs(r).max(axis=1, initial=0.0)
    if (d[m == 0] > 0).any():
        return False, math.inf
    nz = m > 0
    margin = float((d[nz] / (2.0 ** -22 * m[nz])).max()) if nz.any() else 0.0
    return margin <= 1.0, margin


def check_tensor(fq, n: str, e: dict) -> tuple:
    """Returns (list of failing keys, note) for one tensor expectation."""
    kind = fq.tensors[n]["kind"]
    want = GOLDEN_KEYS[golden_class(kind)]
    if set(e) != want:
        return [f"keys missing {sorted(want - set(e))} / extra {sorted(set(e) - want)}"], ""
    got = fq.summary(n, diag=False)
    bad, note = [], ""
    for k in sorted(want):
        if k in ORIG_KEYS:
            continue
        if k in ("first16", "first16_rotated"):
            ok = _same_bits(e[k], got[k])
        else:
            ok = e[k] == got[k]
        if not ok:
            bad.append(k)
    if "orig_f32_sha256" in want and e["orig_f32_sha256"] != got["orig_f32_sha256"]:
        exp = np.frombuffer(base64.b64decode(e["orig_f32_b64"]), dtype="<f4")
        ours = fq.decode(n)[2].reshape(-1)
        ok, mg = rowwise_ok(ours.reshape(e["shape"]) if ours.size == math.prod(e["shape"]) else ours,
                            exp.reshape(e["shape"]) if exp.size == math.prod(e["shape"]) else exp)
        if not ok:
            bad.append(f"orig (rowwise margin {mg:.3g})")
        else:
            note = f"orig: sha differs, rowwise margin {mg:.3g} (allowed, FORMAT.md §7.4)"
    elif "first16_orig" in want and not _same_bits(e["first16_orig"], got["first16_orig"]):
        bad.append("first16_orig")
    return bad, note


def check_entry(key: str, ent: dict, path: str, magic: str) -> int:
    """Compare one `files` entry of a fitq-golden/1 file with the file / folder at path; returns failures."""
    from fitq_read import FitqFile, Refused, sha256_file
    try:
        fq = FitqFile(path, magic=magic)
    except (Refused, OSError) as e:
        print(f"FAIL {key}: refused ({e})")
        return 1
    bad = 0
    extra = set(ent) - {"file_sha256", "bytes", "source_files", "tensors", "weights_sha256", "shards"}
    if extra:
        print(f"FAIL {key}: unknown entry keys {sorted(extra)}")
        bad += 1
    if "file_sha256" in ent and ent["file_sha256"] != sha256_file(fq.path):
        print(f"FAIL {key}: file_sha256")
        bad += 1
    if "bytes" in ent and ent["bytes"] != fq.size:
        print(f"FAIL {key}: bytes {ent['bytes']} != {fq.size}")
        bad += 1
    if "weights_sha256" in ent and ent["weights_sha256"] != fq.weights_sha256:
        print(f"FAIL {key}: weights_sha256 {ent['weights_sha256']} != {fq.weights_sha256}")
        bad += 1
    if "shards" in ent:
        got_shards = [
            {"file": sm["file"], "bytes": sm["bytes"], "sha256": sha256_file(os.path.join(fq.folder, sm["file"]))}
            for sm in fq.shards
        ]
        if ent["shards"] != got_shards:
            print(f"FAIL {key}: shards mismatch")
            bad += 1
    if "source_files" in ent and ent["source_files"] != fq.source_files:
        print(f"FAIL {key}: source_files != meta.source_files")
        bad += 1
    if fq.is_folder and "source_files" not in ent:
        print(f"FAIL {key}: folder entry without source_files")
        bad += 1
    tens = ent.get("tensors", {})
    if not tens:
        print(f"FAIL {key}: no tensor expectations (an entry that checks no tensor proves nothing)")
        bad += 1
    for n in sorted(tens):
        if n not in fq.tensors:
            print(f"FAIL {key} {n}: not in the file")
            bad += 1
            continue
        fails, note = check_tensor(fq, n, tens[n])
        if fails:
            bad += 1
            print(f"FAIL {key} {n}: {', '.join(fails)}")
        elif note:
            print(f"ok   {key} {n}: {note}")
    print(f"{'OK  ' if not bad else 'FAIL'} {key}: {len(tens)} tensors checked of {len(fq.tensors)}, {bad} failing")
    return bad


def check_golden(exp_path: str, file_arg=None, magic: str = "FITQ") -> int:
    with open(exp_path, encoding="utf-8") as f:
        g = json.load(f)
    if type(g) is not dict or g.get("format") != GOLDEN_FORMAT or type(g.get("files")) is not dict:
        print(f"FAIL {exp_path}: not a {GOLDEN_FORMAT} file")
        return 1
    files = g["files"]
    if file_arg:
        key = os.path.basename(os.path.normpath(file_arg))
        if key not in files:
            print(f"FAIL {exp_path}: no entry {key!r} (entries: {sorted(files)})")
            return 1
        todo = {key: file_arg}
    else:
        base = os.path.dirname(os.path.abspath(exp_path))
        todo = {k: os.path.join(base, k) for k in files}
    bad = sum(check_entry(k, files[k], p, magic) for k, p in sorted(todo.items()))
    print(f"check: {len(todo)} files, {bad} failures")
    if not todo:
        print(f"FAIL {exp_path}: no files to check")
        return 1
    return 1 if bad else 0


def main(argv=None) -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="FITQ golden vector & specification verifier (reader2)")
    ap.add_argument("file", nargs="?", help="optional single .fitq file or folder to check against --check")
    ap.add_argument("--vectors", nargs="?", const=os.path.join(repo_root, "FORMAT.md"), metavar="FORMAT.md",
                    help="verify the §6.8 test vectors in FORMAT.md")
    ap.add_argument("--vectors-v2", nargs="?", const=os.path.join(repo_root, "docs", "FORMAT_2_DEV.md"),
                    metavar="FORMAT_2_DEV.md",
                    help="verify the FITQ 2.0-dev weights_sha256 vector and vectors_v2/EXPECTED.json")
    ap.add_argument("--check", metavar="EXPECTED.json", help="verify binary golden files against fitq-golden/1 manifest")
    ap.add_argument("--magic", default="FITQ", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.vectors:
        from fitq_codec import run_vectors
        return run_vectors(a.vectors)
    if a.vectors_v2:
        from fitq_codec import run_vectors_v2
        return run_vectors_v2(a.vectors_v2, a.check or os.path.join(repo_root, "vectors_v2", "EXPECTED.json"))
    if a.check:
        return check_golden(a.check, a.file, a.magic)
    ap.error("pass --vectors [FORMAT.md], --vectors-v2 [docs/FORMAT_2_DEV.md], or --check vectors/EXPECTED.json")
    return 2


if __name__ == "__main__":
    sys.exit(main())
