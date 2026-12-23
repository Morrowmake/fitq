# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CPU tests for verified-receipt cache directory permission self-healing and symlink safety."""
from __future__ import annotations

import os
from pathlib import Path
import stat

import pytest

from fitq.format import hash_scan
from fitq.format.container import NAMES_01, HxFormatError, read as fitq_read
from fitq.format.verified import identity, receipt
from fitq.verify import VerifyError, verify_target
from tests.test_fitq2_safetensors import Writer, _meta_v2, _sample_v2_bundle


def test_verified_cache_self_heals_legacy_group_writable_dir(tmp_path: Path, monkeypatch):
    """A pre-existing user-owned 0o775 verified dir self-heals to 0o700 on publish so HxFile avoids full re-hashing."""
    cache = tmp_path / "verified"
    cache.mkdir(mode=0o775)
    os.chmod(cache, 0o775)
    assert stat.S_IMODE(cache.lstat().st_mode) & 0o022
    monkeypatch.setenv("HXFILE_VERIFIED", str(cache))

    root = tmp_path / "out"
    w = Writer(root, tmp_path / "sp", names=NAMES_01)
    records, _ = _sample_v2_bundle()
    for r in records:
        w.add(r)
    w.close(_meta_v2())
    for p in root.iterdir():
        os.utime(p, (1000, 1000))

    # Read-only lookup on a 0o775 dir MUST still refuse without modifying permissions.
    manifest = root / "fitq_manifest.json"
    shard = next(root.glob("*.safetensors"))
    files = {manifest: identity(manifest), shard: identity(shard)}
    assert receipt(files, "sig", manifest.read_bytes(), publish=False) is False
    assert stat.S_IMODE(cache.lstat().st_mode) & 0o022

    # Full verify_target publishes receipt -> tightens user-owned dir to 0o700 and writes 0o600 receipt.
    verify_target(root, require_folder_files=False)
    assert stat.S_IMODE(cache.lstat().st_mode) == 0o700
    saved = list(cache.glob("*.json"))
    assert len(saved) == 1
    assert stat.S_IMODE(saved[0].lstat().st_mode) & 0o077 == 0

    # Subsequent HxFile open MUST hit the receipt cache with zero full-shard hash_ranges scans.
    calls: list[int] = []
    orig_fn = hash_scan.hash_ranges

    def _spy(*args, **kwargs):
        calls.append(1)
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(hash_scan, "hash_ranges", _spy)
    with fitq_read(root):
        pass
    assert not calls

    # Planted-fault control: tampering with a shard byte MUST still fail loudly.
    raw = bytearray(shard.read_bytes())
    raw[-1] ^= 0x01
    shard.write_bytes(bytes(raw))
    os.utime(shard, (1000, 1000))
    with pytest.raises(HxFormatError):
        fitq_read(root)
    with pytest.raises(VerifyError):
        verify_target(root, require_folder_files=False)


def test_verified_cache_refuses_symlink_dir(tmp_path: Path, monkeypatch):
    """A symlinked verified directory must NEVER be chmodded or trusted."""
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    os.chmod(real_dir, 0o775)
    link_dir = tmp_path / "link_verified"
    link_dir.symlink_to(real_dir)
    monkeypatch.setenv("HXFILE_VERIFIED", str(link_dir))

    f1 = tmp_path / "a.json"
    f2 = tmp_path / "b.safetensors"
    f1.write_bytes(b"{}")
    f2.write_bytes(b"1234")
    os.utime(f1, (1000, 1000))
    os.utime(f2, (1000, 1000))
    files = {f1: identity(f1), f2: identity(f2)}

    assert receipt(files, "deadbeef", b"{}", publish=True) is False
    assert stat.S_IMODE(real_dir.lstat().st_mode) == 0o775
    assert list(real_dir.iterdir()) == []
