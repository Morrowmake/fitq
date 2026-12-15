# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Which converter made an output. Torch-free.

A deployed copy has no git: a ``COMMIT`` record beside ``fitq/`` stores JSON
``{commit, deployed, package_sha256}``; a git checkout answers from git. Every output records
``version()``: the ``.fitq`` file (``meta.converter`` = commit + dirty; no time, so identical
inputs still give identical files), the work directory's ``run.json`` (the whole ``COMMIT``
record) and the output statistics' manifest (``commit``).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
ROOT = HERE.parent
COMMIT_FILE = ROOT / "COMMIT"


def package_hashes(pkg: Path = HERE) -> dict:
    """sha256 of every .py / .cu file of the package and of the model settings files (models/*.json: they decide roles,
    groups and per-model recipe defaults), built extensions and caches excluded, keyed by the path relative to the
    package root."""
    out = {}
    for p in sorted(pkg.rglob("*")):
        code = p.suffix in (".py", ".cu") or (p.suffix == ".json" and p.parent.name == "models")
        if p.is_file() and code and "torch_ext" not in p.parts and "__pycache__" not in p.parts:
            out[str(p.relative_to(pkg.parent))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def package_digest(pkg: Path = HERE) -> str:
    return hashlib.sha256(json.dumps(package_hashes(pkg), sort_keys=True).encode()).hexdigest()


def deploy_record() -> dict | None:
    """The COMMIT record of a deployed copy, None in a git checkout."""
    if not COMMIT_FILE.exists():
        return None
    try:
        d = json.loads(COMMIT_FILE.read_text())
    except json.JSONDecodeError:
        raise RuntimeError(f"{COMMIT_FILE} is not a deploy record (deploy with converter/deploy.sh, never by hand)")
    if not isinstance(d, dict) or not {"commit", "deployed", "package_sha256"} <= set(d):
        raise RuntimeError(f"{COMMIT_FILE} lacks commit / deployed / package_sha256 (deploy with converter/deploy.sh)")
    return d


def version() -> dict:
    """{commit, dirty} of this converter: deploy record (COMMIT), else git checkout, else installed package version."""
    d = deploy_record()
    if d is not None:
        return {"commit": d["commit"], "dirty": package_digest() != d["package_sha256"]}
    if (ROOT / ".git").exists():
        try:
            c = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
            s = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "."], capture_output=True, text=True,
                               check=True)
            return {"commit": c.stdout.strip(), "dirty": bool(s.stdout.strip())}
        except (OSError, subprocess.CalledProcessError):
            pass
    try:
        import importlib.metadata
        pkg_ver = importlib.metadata.version("fitq")
        return {"commit": f"v{pkg_ver}", "dirty": False}
    except Exception:
        return {"commit": f"pkg-{package_digest()[:12]}", "dirty": False}


if __name__ == "__main__":   # python3 -m fitq.convert.runtime.version digest DIR
    import sys
    if sys.argv[1:2] == ["digest"]:
        print(package_digest(Path(sys.argv[2]).resolve() / "fitq"))
    else:
        print(json.dumps(dict(version(), deploy=deploy_record())))
