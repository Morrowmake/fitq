# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""SHA-256 sidecar filename-field checks (``fitq verify``).

Covers:
  1. A digest-matching sidecar that names a DIFFERENT file (e.g. a renamed/branded copy
     keeping the original sidecar) verifies with a warning ("verified (stale name)") —
     previously it passed silently while ``sha256sum -c`` would fail on the filename.
  2. ``--write-sha256`` refreshes such a stale-name sidecar in place (digest must match);
     the refreshed sidecar then verifies clean with no warning.
  3. A digest mismatch still hard-fails.
  4. Binary-mode (``*name``) and digest-only sidecars parse and verify without warnings.
  5. Parser unit cases: filename field extraction, ``*`` stripping, malformed/empty input.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fitq import verify
from fitq.format import container as hx
from fitq.format.records import ExactTensor


def _write_tiny_fitq(path: Path, tmp_path: Path) -> str:
    rec = ExactTensor(
        name="model.language_model.norm.weight",
        tensor=torch.ones(64, dtype=torch.bfloat16),
        role="norms",
    )
    meta = {
        "snapshot": "1.0",
        "partial": None,
        "names": hx.NAMES_01.as_dict(),
    }
    hx.write(path, [rec], meta, spool_dir=tmp_path)
    return verify._file_sha256(path)


def _stale_sidecar(path: Path, sha: str, name: str = "model.fitq") -> None:
    path.write_text(f"{sha}  {name}\n", encoding="utf-8")


def test_stale_sidecar_filename_warns(tmp_path):
    """Digest matches but the sidecar names another file: verify passes WITH a warning."""
    branded = "Brand-4bpw.fitq"
    fitq_path = tmp_path / branded
    sha = _write_tiny_fitq(fitq_path, tmp_path)
    _stale_sidecar(tmp_path / (branded + ".sha256"), sha, name="model.fitq")

    rec = verify.verify_target(fitq_path, require_folder_files=False)
    assert rec["ok"] is True
    assert rec["sha256_sidecar"] == "verified (stale name)"
    assert rec["errors"] == []
    assert any("sha256sum -c would fail" in w for w in rec["warnings"])


def test_stale_sidecar_filename_refresh(tmp_path):
    """--write-sha256 refreshes a stale-name sidecar (digest must match)."""
    branded = "Brand-4bpw.fitq"
    fitq_path = tmp_path / branded
    sha = _write_tiny_fitq(fitq_path, tmp_path)
    sc = tmp_path / (branded + ".sha256")
    _stale_sidecar(sc, sha, name="model.fitq")

    rec = verify.verify_target(fitq_path, write_sha256=True, require_folder_files=False)
    assert rec["ok"] is True
    assert rec["sha256_sidecar"] == "rewritten"
    assert sc.read_text(encoding="utf-8") == f"{sha}  {branded}\n"

    rec2 = verify.verify_target(fitq_path, require_folder_files=False)
    assert rec2["ok"] is True
    assert rec2["sha256_sidecar"] == "verified"
    assert rec2["warnings"] == []


def test_sidecar_digest_mismatch_fails(tmp_path):
    """A digest mismatch hard-fails regardless of the filename field."""
    branded = "Brand-4bpw.fitq"
    fitq_path = tmp_path / branded
    sha = _write_tiny_fitq(fitq_path, tmp_path)
    bad = ("0" * 64) if sha[0] != "0" else ("1" * 64)
    sc = tmp_path / (branded + ".sha256")
    sc.write_text(f"{bad}  {branded}\n", encoding="utf-8")

    with pytest.raises(verify.VerifyError, match="mismatch"):
        verify.verify_target(fitq_path, require_folder_files=False)


def test_sidecar_binary_mode_and_digest_only(tmp_path):
    """Binary-mode (``*name``) and digest-only sidecars verify without warnings."""
    branded = "Brand-4bpw.fitq"
    fitq_path = tmp_path / branded
    sha = _write_tiny_fitq(fitq_path, tmp_path)
    sc = tmp_path / (branded + ".sha256")

    sc.write_text(f"{sha}  *{branded}\n", encoding="utf-8")
    rec = verify.verify_target(fitq_path, require_folder_files=False)
    assert rec["ok"] is True
    assert rec["sha256_sidecar"] == "verified"
    assert rec["warnings"] == []

    sc.write_text(f"{sha}\n", encoding="utf-8")
    rec2 = verify.verify_target(fitq_path, require_folder_files=False)
    assert rec2["ok"] is True
    assert rec2["sha256_sidecar"] == "verified"
    assert rec2["warnings"] == []


def test_parse_sidecar_filename_field(tmp_path):
    """Parser: optional filename field, ``*`` stripping, malformed/empty refusal."""
    sc = tmp_path / "x.sha256"

    sc.write_text("A" * 64 + "  model.fitq\n", encoding="utf-8")
    assert verify._parse_sha256_sidecar(sc) == ("a" * 64, "model.fitq")

    sc.write_text("B" * 64 + " *model.fitq\n", encoding="utf-8")
    assert verify._parse_sha256_sidecar(sc) == ("b" * 64, "model.fitq")

    sc.write_text("C" * 64 + "\n", encoding="utf-8")
    assert verify._parse_sha256_sidecar(sc) == ("c" * 64, None)

    sc.write_text("nothex\n", encoding="utf-8")
    with pytest.raises(verify.VerifyError, match="malformed"):
        verify._parse_sha256_sidecar(sc)

    sc.write_text("", encoding="utf-8")
    with pytest.raises(verify.VerifyError, match="empty"):
        verify._parse_sha256_sidecar(sc)
