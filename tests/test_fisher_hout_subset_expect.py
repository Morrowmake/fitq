# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Verify HoutSource allows prefix-subset fisher_hutchinson H_out and refuses mismatches."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from fitq.convert.sources import HoutSource, InputError


def _write_manifest(d: Path, man: dict) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return d


def _base_expect() -> dict:
    return {
        "model": {"arch": "qwen4", "sha": "m1"},
        "text": {
            "text_id": "ingest_abc",
            "ids_sha256": "corpus_sha_full",
            "rows": 781,
            "base_ids_sha256": "base_781_sha",
        },
        "seed": 0,
        "position_weights": None,
        "kl_mask_sha256": "kl_781_sha",
        "valid_mask_sha256": "vm_781_sha",
        "domain_weight_sha256": "dw_781_sha",
        "arith": {"experts": "off", "sums": "split"},
    }


def _fh_manifest(rows: int = 128, *, ids_sha: str = "corpus_sha_full", kl_sha: str | None = "kl_128_sha",
                 vm_sha: str | None = "vm_128_sha", estimator: str = "fisher_hutchinson") -> dict:
    man = {
        "estimator": estimator,
        "probes": 2,
        "labels_k": 1,
        "model": {"arch": "qwen4", "sha": "m1"},
        "text": {
            "text_id": "ingest_abc",
            "ids_sha256": ids_sha,
            "rows": rows,
            "base_ids_sha256": f"base_{rows}_sha",
        },
        "seed": 0,
        "position_weights": None,
        "arith": {"experts": "off", "sums": "split"},
        "files": {},
    }
    if kl_sha is not None:
        man["kl_mask_sha256"] = kl_sha
    if vm_sha is not None:
        man["valid_mask_sha256"] = vm_sha
    return man


def test_fisher_hutchinson_subset_rows_accepted(tmp_path: Path) -> None:
    d = _write_manifest(tmp_path / "hout_128", _fh_manifest(rows=128))
    src = HoutSource(d, legacy=False, expect=_base_expect(), experts_optional=True)
    assert src.manifest["text"]["rows"] == 128


def test_fisher_hutchinson_wrong_corpus_sha_refused(tmp_path: Path) -> None:
    d = _write_manifest(tmp_path / "hout_bad_corpus", _fh_manifest(rows=128, ids_sha="other_corpus"))
    with pytest.raises(InputError, match="text="):
        HoutSource(d, legacy=False, expect=_base_expect(), experts_optional=True)


def test_fisher_hutchinson_missing_kl_mask_refused(tmp_path: Path) -> None:
    d = _write_manifest(tmp_path / "hout_no_kl", _fh_manifest(rows=128, kl_sha=None))
    with pytest.raises(InputError, match="kl_mask_sha256="):
        HoutSource(d, legacy=False, expect=_base_expect(), experts_optional=True)


def test_fisher_hutchinson_more_rows_than_convert_refused(tmp_path: Path) -> None:
    d = _write_manifest(tmp_path / "hout_900", _fh_manifest(rows=900))
    with pytest.raises(InputError, match="text="):
        HoutSource(d, legacy=False, expect=_base_expect(), experts_optional=True)


def test_non_fisher_hutchinson_subset_still_refused(tmp_path: Path) -> None:
    d = _write_manifest(tmp_path / "hout_standalone", _fh_manifest(rows=128, estimator="standalone"))
    with pytest.raises(InputError, match="text="):
        HoutSource(d, legacy=False, expect=_base_expect(), experts_optional=True)
