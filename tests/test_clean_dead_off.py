# SPDX-License-Identifier: Apache-2.0
"""Without ``--clean-dead`` a conversion is what it was before the option existed.

Two things are pinned here. First, no cleaning code takes part: nothing of ``fitq.convert.clean_dead`` that decides
or rearranges is called, no share accumulator is built, and the package says nothing about cleaning. Second, the
only fields of a package that depend on the converter's source at all are the ones in :data:`CODE_DIGEST_FIELDS`:
the converter's digest of its own files and the signatures derived from it. A comparison of this revision with
another one therefore has to find every file equal except these manifest fields; the same list is used for the
comparison against the base revision that the pull request reports.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from fitq.convert import clean_dead as cd
from fitq.convert import clean_dead_shares as cds
from fitq.convert import driver as fq_driver
from fitq.convert import expert_post_fast
from fitq.format.container import MANIFEST_NAME
from tests.test_multi_output_convert import (  # noqa: F401  (fixtures)
    _base_driver_argv,
    _make_calib_dir,
    _make_tiny_moe_ling3,
    _run_driver,
    _stub_transformers_version_if_missing,
    _write_4bpw_and_2bpw_maps,
    cpu_trellis,
)

# Manifest fields that follow from the converter's own source files, as flattened paths under ``meta``.
CODE_DIGEST_FIELDS = (
    "converter.commit",
    "converter.dirty",
    "signature_inputs.package.sha256",
    "signature",
    "signature_sha256",
)
# ... and, in a run with several outputs, the signature of every other output, which the primary's manifest names.
ALSO_OUTPUT_SIG = ("signature_inputs.also_outputs.", ".sig")


def _flat(doc, prefix: str = "") -> dict:
    out = {}
    if isinstance(doc, dict):
        for k, v in doc.items():
            out.update(_flat(v, f"{prefix}{k}."))
    elif isinstance(doc, list):
        for i, v in enumerate(doc):
            out.update(_flat(v, f"{prefix}{i}."))
    else:
        out[prefix[:-1]] = doc
    return out


def code_digest_field(path: str) -> bool:
    return path in CODE_DIGEST_FIELDS or (path.startswith(ALSO_OUTPUT_SIG[0]) and path.endswith(ALSO_OUTPUT_SIG[1]))


def package_differences(a: Path, b: Path) -> tuple[list[str], list[str]]:
    """``(files that differ besides the manifest, manifest fields under meta that differ)`` of two package folders
    with the same file names; the tensor table of the manifest counts as a file."""
    names = sorted(p.name for p in a.iterdir() if p.is_file())
    assert names == sorted(p.name for p in b.iterdir() if p.is_file())
    files = [n for n in names if n != MANIFEST_NAME and (a / n).read_bytes() != (b / n).read_bytes()]
    ma, mb = (json.loads((d / MANIFEST_NAME).read_text()) for d in (a, b))
    if {k: v for k, v in ma.items() if k != "meta"} != {k: v for k, v in mb.items() if k != "meta"}:
        files.append(f"{MANIFEST_NAME} outside meta")
    fa, fb = _flat(ma["meta"]), _flat(mb["meta"])
    return files, sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))


@pytest.fixture
def model(tmp_path: Path):
    model_dir = _make_tiny_moe_ling3(tmp_path / "model", balanced_router=True)
    return model_dir, _make_calib_dir(tmp_path / "calib", rows=8, seq_len=32)


def _convert(tmp_path: Path, model, tag: str, extra: list[str], **kw) -> Path:
    out = tmp_path / f"out_{tag}"
    argv = _base_driver_argv(*model, out, tmp_path / f"work_{tag}", extra=extra, **kw)
    _run_driver(argv if "--width-map" in argv else [x for x in argv if x != "--allow-split-groups"])
    return out


def test_off_runs_no_cleaning_code_and_records_nothing(tmp_path: Path, model, cpu_trellis, monkeypatch):
    called: list[str] = []

    def spy(owner, name: str) -> None:
        real = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *a, **k: (called.append(name), real(*a, **k))[1])

    for name in ("structural_live", "kept_blocks", "marked", "summary_from_stats", "written_summary", "gate_rules_for"):
        spy(cd, name)
    for name in ("select_weight", "select_stats"):      # where rounding calls them
        spy(expert_post_fast, name)
    for name in ("ShareAccum", "ShareSink", "load_shares", "file_digest"):
        spy(cds, name)
    default = _convert(tmp_path, model, "default", [])
    named = _convert(tmp_path, model, "none", ["--clean-dead", "none"])
    assert called == []
    assert package_differences(default, named) == ([], [])
    meta = json.loads((default / MANIFEST_NAME).read_text())["meta"]
    assert "required_features" not in meta and cd.FEATURE not in meta and "clean_dead" not in meta["recipe"]
    assert "clean_dead" not in meta["recipe"]["deviations"]
    for tag in ("default", "none"):
        run = json.loads((tmp_path / f"work_{tag}" / "run.json").read_text())
        assert "clean_dead" not in run
        assert not any("clean_dead" in st or "clean_dead_rule" in st for st in run["stats"].values())


def test_another_code_digest_changes_exactly_the_listed_manifest_fields(tmp_path: Path, model, cpu_trellis, monkeypatch):
    """The converter with a different digest of its own source files, as any other revision of the code has: every
    weight, index and statistics file is the same, and the manifests differ in fields of the list only."""
    map4, map2 = _write_4bpw_and_2bpw_maps(tmp_path, model[0])

    def both(tag: str) -> list[Path]:
        one = _convert(tmp_path, model, f"{tag}_one", [])
        second = tmp_path / f"out_{tag}_second"
        two = _convert(tmp_path, model, f"{tag}_two", ["--also-out", f"{second}={map2}"], width_map=map4)
        return [one, two, second]

    here = both("here")
    monkeypatch.setattr(fq_driver, "package_digest", lambda *a, **k: "0" * 64)
    other = both("other")
    for a, b in zip(here, other):
        files, fields = package_differences(a, b)
        assert files == []
        assert fields and all(code_digest_field(f) for f in fields), fields
        assert {"signature_inputs.package.sha256", "signature", "signature_sha256"} <= set(fields)
    # the primary of the run with two outputs names the other output's signature
    assert any(f.startswith(ALSO_OUTPUT_SIG[0]) for f in package_differences(here[1], other[1])[1])
