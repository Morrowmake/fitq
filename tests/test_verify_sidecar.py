# SPDX-License-Identifier: Apache-2.0
"""Whole-file SHA-256 sidecar handling in ``fitq verify`` (issue #35).

A sidecar written by ``sha256sum`` names the file it hashes. ``fitq verify`` used to keep only the
digest, so a renamed model with a stale name inside the sidecar verified here and then failed under
``sha256sum -c``. These tests pin the parse, the warning path, the hard failure on a digest mismatch,
and the ``--write-sha256`` refresh.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from fitq.verify import VerifyError, _check_sha256_sidecar, _parse_sha256_sidecar

DIGEST = "a" * 64
OTHER_DIGEST = "b" * 64


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


# --- parsing ----------------------------------------------------------------------------------------


def test_parse_returns_digest_and_name(tmp_path: Path) -> None:
    sidecar = _write(tmp_path / "Foo.fitq.sha256", f"{DIGEST}  model.fitq\n")
    assert _parse_sha256_sidecar(sidecar) == (DIGEST, "model.fitq")


def test_parse_without_name(tmp_path: Path) -> None:
    sidecar = _write(tmp_path / "Foo.fitq.sha256", f"{DIGEST}\n")
    assert _parse_sha256_sidecar(sidecar) == (DIGEST, None)


def test_parse_strips_binary_mode_marker(tmp_path: Path) -> None:
    sidecar = _write(tmp_path / "Foo.fitq.sha256", f"{DIGEST} *model.fitq\n")
    assert _parse_sha256_sidecar(sidecar) == (DIGEST, "model.fitq")


def test_parse_uppercase_digest_is_lowered(tmp_path: Path) -> None:
    sidecar = _write(tmp_path / "Foo.fitq.sha256", f"{DIGEST.upper()}  model.fitq\n")
    assert _parse_sha256_sidecar(sidecar) == (DIGEST, "model.fitq")


def test_parse_rejects_malformed_digest(tmp_path: Path) -> None:
    sidecar = _write(tmp_path / "Foo.fitq.sha256", "not-a-digest  model.fitq\n")
    with pytest.raises(VerifyError, match="malformed SHA-256 digest"):
        _parse_sha256_sidecar(sidecar)


def test_parse_rejects_empty_sidecar(tmp_path: Path) -> None:
    sidecar = _write(tmp_path / "Foo.fitq.sha256", "\n")
    with pytest.raises(VerifyError, match="empty sha256 sidecar"):
        _parse_sha256_sidecar(sidecar)


# --- checking ---------------------------------------------------------------------------------------


def test_matching_digest_with_stale_name_warns_and_passes(tmp_path: Path) -> None:
    fitq = tmp_path / "Foo-FITQ-3.50bpw.fitq"
    fitq.write_bytes(b"weights")
    sidecar = _write(tmp_path / "Foo-FITQ-3.50bpw.fitq.sha256", f"{DIGEST}  model.fitq\n")
    errors: list[str] = []
    warnings: list[str] = []

    status = _check_sha256_sidecar(fitq, DIGEST, sidecar, False, errors, warnings)

    assert status == "verified (filename differs)"
    assert errors == []
    assert len(warnings) == 1
    assert "model.fitq" in warnings[0] and fitq.name in warnings[0]
    # No --write-sha256: the sidecar is left exactly as published.
    assert sidecar.read_text(encoding="utf-8") == f"{DIGEST}  model.fitq\n"


def test_matching_digest_and_name_verifies_silently(tmp_path: Path) -> None:
    fitq = tmp_path / "model.fitq"
    fitq.write_bytes(b"weights")
    sidecar = _write(tmp_path / "model.fitq.sha256", f"{DIGEST}  model.fitq\n")
    errors: list[str] = []
    warnings: list[str] = []

    assert _check_sha256_sidecar(fitq, DIGEST, sidecar, False, errors, warnings) == "verified"
    assert errors == [] and warnings == []


def test_digest_mismatch_fails_hard_even_with_write_flag(tmp_path: Path) -> None:
    fitq = tmp_path / "model.fitq"
    fitq.write_bytes(b"weights")
    original = f"{OTHER_DIGEST}  model.fitq\n"
    sidecar = _write(tmp_path / "model.fitq.sha256", original)
    errors: list[str] = []
    warnings: list[str] = []

    status = _check_sha256_sidecar(fitq, DIGEST, sidecar, True, errors, warnings)

    assert status == "mismatch"
    assert len(errors) == 1 and "mismatch" in errors[0]
    assert warnings == []
    # --write-sha256 must not paper over a real digest mismatch.
    assert sidecar.read_text(encoding="utf-8") == original


def test_write_sha256_refreshes_a_stale_name(tmp_path: Path) -> None:
    fitq = tmp_path / "Foo-FITQ-3.50bpw.fitq"
    fitq.write_bytes(b"weights")
    sidecar = _write(tmp_path / "Foo-FITQ-3.50bpw.fitq.sha256", f"{DIGEST}  model.fitq\n")
    errors: list[str] = []
    warnings: list[str] = []

    status = _check_sha256_sidecar(fitq, DIGEST, sidecar, True, errors, warnings)

    assert status == "refreshed"
    assert sidecar.read_text(encoding="utf-8") == f"{DIGEST}  Foo-FITQ-3.50bpw.fitq\n"
    assert errors == [] and warnings == []


def test_write_sha256_does_not_refresh_when_other_errors_exist(tmp_path: Path) -> None:
    fitq = tmp_path / "Foo-FITQ-3.50bpw.fitq"
    fitq.write_bytes(b"weights")
    original = f"{DIGEST}  model.fitq\n"
    sidecar = _write(tmp_path / "Foo-FITQ-3.50bpw.fitq.sha256", original)
    errors = ["meta.drafter.target: missing or not an object (SPEC §4.2.4)"]
    warnings: list[str] = []

    status = _check_sha256_sidecar(fitq, DIGEST, sidecar, True, errors, warnings)

    assert status == "verified (filename differs)"
    assert sidecar.read_text(encoding="utf-8") == original
    assert len(warnings) == 1


def test_invalid_sidecar_is_reported_not_raised(tmp_path: Path) -> None:
    fitq = tmp_path / "model.fitq"
    fitq.write_bytes(b"weights")
    sidecar = _write(tmp_path / "model.fitq.sha256", "junk\n")
    errors: list[str] = []
    warnings: list[str] = []

    assert _check_sha256_sidecar(fitq, DIGEST, sidecar, False, errors, warnings) == "invalid"
    assert errors and "malformed" in errors[0]
    assert warnings == []


def test_absent_sidecar_written_only_with_flag(tmp_path: Path) -> None:
    fitq = tmp_path / "model.fitq"
    fitq.write_bytes(b"weights")
    sidecar = tmp_path / "model.fitq.sha256"
    errors: list[str] = []
    warnings: list[str] = []

    assert _check_sha256_sidecar(fitq, DIGEST, sidecar, False, errors, warnings) == "absent"
    assert not sidecar.exists()

    assert _check_sha256_sidecar(fitq, DIGEST, sidecar, True, errors, warnings) == "written"
    assert sidecar.read_text(encoding="utf-8") == f"{DIGEST}  model.fitq\n"
