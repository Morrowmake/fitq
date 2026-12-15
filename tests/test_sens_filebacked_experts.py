# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""File-backed packed expert sources in the sensitivity sweep (``fitq.budget``).

Runs the sweep four ways on the tiny packed-expert (mxfp4) Ergo fixture, as separate
processes (the machinery holds per-process state):

  A0: no env knob (default off = stock)  -> no inventory lines
  A1: FITQ_SENS_EXPERT_SOURCE=auto   -> file-backed where the source is memmappable
  A2: FITQ_SENS_EXPERT_SOURCE=force  -> file-backed + in-place stand-ins + chunked spill
  A3: FITQ_SENS_EXPERT_SOURCE=off    -> stock anonymous copies, silent

Gates:
  1. every arm exits 0;
  2. sensitivity.json is byte-identical across ALL arms — swapping the anonymous
     numpy copies for read-only memmaps of the same packed regions must not change
     a single output byte;
  3. A1/A2 print the per-layer ``sens-expert-src`` inventory line and every layer
     with captured sources reports ``src_anon_bytes == 0`` and ``src_file_bytes > 0``
     (the anonymous copy is structurally gone); A0/A3 print no inventory lines.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from tests.test_ergo_family import _make_synthetic_ergo_dir

REPO_ROOT = Path(__file__).resolve().parents[1]
ROWS, SEQ_LEN = 32, 128
CALIB_TEXT = ("the quick brown fox jumps over the lazy dog. " * 64 + "\n") * 4


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _env(mode: str | None) -> dict[str, str]:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "CUDA_VISIBLE_DEVICES": ""}
    if mode is not None:
        env["FITQ_SENS_EXPERT_SOURCE"] = mode
    return env


def _ensure_tokenizer(model_dir: Path, text_files: list[Path]) -> None:
    """Replace the synthetic fixture's stub tokenizer with one built from the calib text."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    cfg = json.loads((model_dir / "config.json").read_text())
    vocab_size = int(cfg.get("vocab_size") or cfg["text_config"]["vocab_size"])
    text = "".join(p.read_text(errors="ignore") for p in text_files)
    specials = ["<unk>", "<s>", "</s>", "<pad>"]
    chars = [c for c, _ in Counter(text).most_common(vocab_size - len(specials))]
    vocab = {t: i for i, t in enumerate(specials + chars)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    tok.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>", pad_token="<pad>"
    )
    fast.save_pretrained(str(model_dir))


def _run(argv: list[str], env: dict[str, str], timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(argv, env=env, capture_output=True, text=True, timeout=timeout)


def test_sens_filebacked_experts_bit_transparent(tmp_path):
    """4-arm sweep on the mxfp4 fixture: byte-identical output, anon copies gone."""
    model = tmp_path / "ergo-mxfp4"
    _make_synthetic_ergo_dir(model, mxfp4=True)
    calib = tmp_path / "calib.txt"
    calib.write_text(CALIB_TEXT, encoding="utf-8")
    _ensure_tokenizer(model, [calib])

    packed = tmp_path / "packed"
    r = _run(
        [sys.executable, "-m", "fitq.text.ingest", "--model", str(model),
         "--specs", str(calib), "--out", str(packed), "--rows", str(ROWS), "--seq-len", str(SEQ_LEN)],
        _env(None), 600,
    )
    assert r.returncode == 0, f"ingest failed rc={r.returncode}: {r.stderr[-800:]}"

    arms = {"A0": None, "A1": "auto", "A2": "force", "A3": "off"}
    shas: dict[str, str] = {}
    blobs: dict[str, str] = {}
    for tag, mode in arms.items():
        out = tmp_path / tag
        r = _run(
            [sys.executable, "-m", "fitq.budget.auto_sensitivity", "--model", str(model),
             "--text", str(packed), "--out", str(out), "--device", "cpu", "--seed", "0"],
            _env(mode), 1800,
        )
        blob = r.stdout + r.stderr
        assert r.returncode == 0, f"{tag} failed rc={r.returncode}: {blob[-800:]}"
        sj = out / "sensitivity.json"
        assert sj.is_file(), f"{tag}: no sensitivity.json written"
        shas[tag] = _sha256(sj)
        blobs[tag] = blob

    # Gate 2: byte-identical across all arms (read-transparency of the memmaps).
    assert len(set(shas.values())) == 1, f"sensitivity.json differs across arms: {shas}"

    # Gate 3: inventory lines only when the knob is active; every captured source
    # must be file-backed (anon copy gone, file bytes present).
    for tag in ("A0", "A3"):
        assert "sens-expert-src" not in blobs[tag], f"{tag}: unexpected inventory line"
    n_source_layers = 0
    for tag in ("A1", "A2"):
        lines = [ln for ln in blobs[tag].splitlines() if "sens-expert-src: layer=" in ln]
        assert lines, f"{tag}: no per-layer inventory lines (fixture has no packed experts?)"
        assert "sens-expert-src: mode " in blobs[tag], f"{tag}: missing mode announcement"
        for ln in lines:
            fields = dict(kv.split("=", 1) for kv in ln.split() if "=" in kv)
            if int(fields["src_tensors"]) > 0:
                n_source_layers += 1
                assert int(fields["src_anon_bytes"]) == 0, f"{tag}: anon copy retained: {ln}"
                assert int(fields["src_file_bytes"]) > 0, f"{tag}: no file-backed bytes: {ln}"
    assert n_source_layers > 0, "no layer captured packed sources"


def test_parse_sens_expert_source_mode_refuses_unknown(tmp_path, monkeypatch):
    """The env knob only accepts auto|force|off (typo must fail loudly, not silently pass)."""
    from fitq.budget.auto_sensitivity import _sens_expert_source_mode

    monkeypatch.delenv("FITQ_SENS_EXPERT_SOURCE", raising=False)
    assert _sens_expert_source_mode() == "off"
    for mode, want in (("off", "off"), ("force", "force"), ("auto", "auto"), ("Force", "force")):
        monkeypatch.setenv("FITQ_SENS_EXPERT_SOURCE", mode)
        assert _sens_expert_source_mode() == want
    for bad in ("on", "yes", ""):
        monkeypatch.setenv("FITQ_SENS_EXPERT_SOURCE", bad)
        with pytest.raises(Exception, match="FITQ_SENS_EXPERT_SOURCE"):
            _sens_expert_source_mode()
