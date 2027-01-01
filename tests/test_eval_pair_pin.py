# SPDX-License-Identifier: Apache-2.0
"""Local copy checks before multi-host evaluation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "docs/pair_pin.py"
INDEX = "model.safetensors.index.json"


def _run(root, command, *args, status=0):
    result = subprocess.run([sys.executable, SCRIPT, command, root, *args], capture_output=True)
    assert result.returncode == status, result.stderr
    if status:
        assert result.stderr and not result.stdout
        assert b"Traceback" not in result.stderr
    return result.stdout


def _weights(value):
    return {key: np.array([value], dtype=np.float32) for key in ("model.norm.weight", "lm_head.weight")}


@pytest.fixture
def pair(tmp_path):
    root = tmp_path / "publisher"
    original = root / "original"
    original.mkdir(parents=True)
    (original / "config.json").write_text('{"model_type":"test"}')
    save_file(_weights(1.0), str(original / "model.safetensors"))
    shutil.copytree(REPO / "vectors_v2/sharded", root / "fitq")
    return root


def test_relocated_pair_matches_sorted_checksums(pair, tmp_path):
    sums = b""
    for path in sorted(pair.glob("*/*")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        sums += f"{digest}  {path.relative_to(pair).as_posix()}\n".encode()
    assert _run(pair, "sums") == sums
    pin = _run(pair, "pin").decode().strip()
    assert pin == hashlib.sha256(sums).hexdigest()
    worker = shutil.copytree(pair, tmp_path / "worker copy")
    _run(worker, "check", "--pin", pin)
    _run(worker, "check", "--pin", pin[:-1], status=2)
    (worker / "original/extra.json").write_text("{}")
    _run(worker, "check", "--pin", pin, status=1)


def test_stale_original_index_survives_copy_of_every_expected_file(pair, tmp_path):
    pin = _run(pair, "pin").decode().strip()
    worker = tmp_path / "worker"
    original = worker / "original"
    original.mkdir(parents=True)
    old_map = {}
    for i, (key, tensor) in enumerate(_weights(2.0).items(), 1):
        old_map[key] = f"model-{i:05d}-of-00002.safetensors"
        save_file({key: tensor}, str(original / old_map[key]))
    (original / INDEX).write_text(json.dumps({"weight_map": old_map}))

    shutil.copytree(pair, worker, dirs_exist_ok=True)
    for path in pair.glob("*/*"):
        assert (worker / path.relative_to(pair)).read_bytes() == path.read_bytes()
    name = "model.norm.weight"
    indexed = json.loads((original / INDEX).read_text())["weight_map"][name]
    assert load_file(str(original / indexed))[name].item() == 2.0
    assert load_file(str(original / "model.safetensors"))[name].item() == 1.0
    _run(worker, "pin", status=1)
    _run(worker, "check", "--pin", pin, status=1)


def test_changed_original_with_same_size_and_mtime(pair):
    pin = _run(pair, "pin").decode().strip()
    path = pair / "original/model.safetensors"
    before = path.stat()
    save_file(_weights(2.0), str(path))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    _run(pair, "check", "--pin", pin, status=1)


def test_index_membership_allows_numbering_gaps_and_mtp(pair):
    # Only exercise the physical inventory. Fitq verifies the manifest separately.
    folder = pair / "fitq"
    index = json.loads((folder / INDEX).read_text())
    mapping = index["weight_map"]
    old = sorted(set(mapping.values()))[1]
    new = "model-mtp-00001-of-00001.safetensors"
    (folder / old).rename(folder / new)
    for key, filename in mapping.items():
        if filename == old:
            mapping[key] = new
    (folder / INDEX).write_text(json.dumps(index))
    pin = _run(pair, "pin").decode().strip()
    _run(pair, "check", "--pin", pin)
    (folder / new).unlink()
    _run(pair, "pin", status=1)


@pytest.mark.parametrize("missing", ["original/config.json", "fitq/fitq_manifest.json", f"fitq/{INDEX}"])
def test_missing_required_file(pair, missing):
    (pair / missing).unlink()
    _run(pair, "pin", status=1)


@pytest.mark.parametrize("index", [
    "{",
    "[]",
    '{"weight_map":{}}',
    '{"weight_map":{"a":[]}}',
    '{"weight_map":{"a":"../model.safetensors"}}',
    pytest.param("[" * 2000 + "]" * 2000, id="deep-nesting"),
])
def test_malformed_or_nonlocal_index(pair, index):
    (pair / "original" / INDEX).write_text(index)
    _run(pair, "pin", status=1)


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "nested", "hidden"])
def test_unsupported_entries(pair, tmp_path, kind):
    folder = pair / "original"
    if kind == "symlink":
        index = tmp_path / INDEX
        index.write_text('{"weight_map":{"a":"model.safetensors"}}')
        (folder / INDEX).symlink_to(index)
    elif kind == "hardlink":
        os.link(folder / "model.safetensors", tmp_path / "copy")
    elif kind == "nested":
        (folder / "nested").mkdir()
    else:
        (folder / ".partial").touch()
    _run(pair, "pin", status=1)
