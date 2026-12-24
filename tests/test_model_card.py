# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for auto-generated FITQ 2.0 model cards (``fitq/convert/model_card.py``)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from fitq.convert.model_card import (
    MODEL_CARD_MARKER,
    infer_base_model,
    parse_source_license,
    write_model_card,
)
from fitq.format import container as hx
from fitq.format.codes import CodeChoice
from fitq.format.container import (
    NAMES_01,
    ExactTensor,
    PackedTensor,
    Plain8Tensor,
    SignVector,
    Writer,
)
from fitq.format.tables import int8_rows

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_frontmatter(md_text: str) -> dict[str, object]:
    """Minimal strict parser for our YAML frontmatter (no external PyYAML dependency required)."""
    lines = md_text.splitlines()
    assert lines and lines[0].strip() == "---", "Missing opening YAML frontmatter delimiter"
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    assert end_idx is not None, "Missing closing YAML frontmatter delimiter"
    out: dict[str, object] = {}
    cur_list_key: str | None = None
    for ln in lines[1:end_idx]:
        if not ln.strip():
            continue
        if ln.startswith("  - "):
            assert cur_list_key is not None
            assert isinstance(out[cur_list_key], list)
            out[cur_list_key].append(ln[4:].strip())
            continue
        cur_list_key = None
        k, sep, v = ln.partition(":")
        assert sep == ":", f"Invalid YAML line: {ln!r}"
        k = k.strip()
        v = v.strip()
        if not v:
            out[k] = []
            cur_list_key = k
        else:
            if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
                v = v[1:-1]
            out[k] = v
    return out


def _build_tiny_v2_folder(
    out_dir: Path,
    tmp_path: Path,
    *,
    include_vision: bool = False,
    include_host_table: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cc3 = CodeChoice("fq3", snapshot="2.0-dev")
    cc4 = CodeChoice("fq4", snapshot="2.0-dev")
    rec_sig = SignVector(key="L0.in.self_attn.q_proj", neg=torch.zeros(64, dtype=torch.bool), block=64)
    st3 = torch.zeros((4, 4, 256 // cc3.V), dtype=torch.int64)
    st4 = torch.zeros((4, 4, 256 // cc4.V), dtype=torch.int64)
    rec_q = PackedTensor(
        name="model.language_model.layers.0.self_attn.q_proj.weight",
        layer=0,
        shape=(64, 64),
        states=st3,
        s_row=torch.ones(64, dtype=torch.float32) * 0.1,
        code=cc3.describe(),
        sign_in="L0.in.self_attn.q_proj",
        rot_in=64,
        out_neg=None,
        rot_out=1,
        role="attn",
    )
    rec_o = PackedTensor(
        name="model.language_model.layers.0.self_attn.o_proj.weight",
        layer=0,
        shape=(64, 64),
        states=st4,
        s_row=torch.ones(64, dtype=torch.float32) * 0.1,
        code=cc4.describe(),
        sign_in="L0.in.self_attn.q_proj",
        rot_in=64,
        out_neg=None,
        rot_out=1,
        role="attn",
    )
    rec_head = Plain8Tensor(
        name="lm_head.weight",
        layer=-1,
        shape=(64, 64),
        u8=torch.full((64, 64), 128, dtype=torch.uint8),
        s_row=torch.ones(64, dtype=torch.float32) * 0.1,
        sign_in=None,
        rot_in=1,
        out_neg=None,
        rot_out=1,
        role="head",
    )
    rec_norm = ExactTensor(
        name="model.language_model.layers.0.input_layernorm.weight",
        tensor=torch.ones(64, dtype=torch.bfloat16),
        role="norms",
    )
    w = Writer(out_dir, tmp_path / f"sp_{out_dir.name}", names=NAMES_01)
    for r in (rec_sig, rec_q, rec_o, rec_head, rec_norm):
        w.add(r)
    if include_vision:
        w.add(ExactTensor(name="model.visual.patch_embed.weight", tensor=torch.ones((16, 16), dtype=torch.bfloat16), role="vision"))
    if include_host_table:
        trec, _ = int8_rows("model.ple_embedding.ngram.weight", torch.randn(32, 64, dtype=torch.float32), role="table")
        w.add(trec)
    w.close({"snapshot": "2.0-dev", "names": NAMES_01.as_dict(), "partial": None, "a8_block_size": 128})
    return out_dir


def test_write_model_card_frontmatter_codes_and_no_path_leaks(tmp_path: Path):
    """Auto-generated README.md has valid YAML frontmatter, loader warning, exact codes/bpw, and zero path leaks."""
    src_dir = tmp_path / "models--AcmeOrg--Acme-8B" / "snapshots" / "deadbeef"
    src_dir.mkdir(parents=True)
    (src_dir / "config.json").write_text(json.dumps({"_name_or_path": "/home/alice/private/Acme-8B"}), encoding="utf-8")
    (src_dir / "README.md").write_text(
        "---\nlicense: apache-2.0\ntags:\n  - text-generation\n---\n# Acme-8B\n",
        encoding="utf-8",
    )
    out_dir = _build_tiny_v2_folder(tmp_path / "out_card", tmp_path, include_vision=True, include_host_table=True)

    written = write_model_card(out_dir, source_model_dir=src_dir)
    assert written == out_dir / "README.md"
    assert written.is_file()
    txt = written.read_text(encoding="utf-8")

    # Valid YAML frontmatter
    fm = _parse_frontmatter(txt)
    assert fm["base_model"] == "AcmeOrg/Acme-8B"
    assert fm["base_model_relation"] == "quantized"
    assert fm["license"] == "apache-2.0"
    assert fm["pipeline_tag"] == "image-text-to-text"
    assert fm["tags"] == ["fitq", "quantized"]

    # No noisy loader compatibility warning banner
    assert "Loader Compatibility" not in txt
    assert "random weights" not in txt

    # Exact canonical title bpw (excludes lm_head plain8, vision, host table, norms): (3.0 + 4.0)/2 = 3.50 bpw
    assert "# Acme-8B (FITQ 2.0 — 3.50 bpw)" in txt
    assert json.loads((out_dir / "fitq_manifest.json").read_text(encoding="utf-8"))["meta"]["final_bpw"] == 3.5

    # Exact codes + exact bits/weight + text vs total GPU size + host table + TP compatibility listed
    assert "`fq3`" in txt and "`3.00 bpw`" in txt
    assert "`fq4`" in txt and "`4.00 bpw`" in txt
    assert "`plain8`" in txt and "`8.00 bpw`" in txt
    assert "Text GPU Weights" in txt
    assert "Total GPU Weights" in txt
    assert "Host Tables" in txt and "`int8row`" in txt
    assert "TP=1" in txt

    # Zero local path leaks anywhere in generated README.md
    assert "/home/" not in txt
    assert "/Users/" not in txt
    assert "/mnt/" not in txt
    assert str(tmp_path) not in txt
    assert not re.search(r"(?:^|[\s`\"'])/(?:tmp|var|private|home|Users|mnt)/", txt)


def test_write_model_card_preserves_unrelated_readme_and_updates_generated(tmp_path: Path):
    """write_model_card never overwrites an unrelated hand-authored README.md, but atomically updates FITQ-generated ones."""
    out_dir = _build_tiny_v2_folder(tmp_path / "out_preserve", tmp_path)
    readme_p = out_dir / "README.md"
    custom_text = "# My Custom Model Card\nDo not overwrite me.\n"
    readme_p.write_text(custom_text, encoding="utf-8")

    assert write_model_card(out_dir) is None
    assert readme_p.read_text(encoding="utf-8") == custom_text

    # Once a FITQ-generated card exists, re-running updates it cleanly
    readme_p.unlink()
    p1 = write_model_card(out_dir, base_model_hint="Org/ModelA")
    assert p1 == readme_p
    assert MODEL_CARD_MARKER in readme_p.read_text(encoding="utf-8")
    p2 = write_model_card(out_dir, base_model_hint="Org/ModelB")
    assert p2 == readme_p
    assert "base_model: Org/ModelB" in readme_p.read_text(encoding="utf-8")
    # Atomic write left no stray .tmp files behind
    assert not list(out_dir.glob("*.tmp"))


def test_infer_base_model_and_license_edge_cases(tmp_path: Path):
    """infer_base_model strips local paths cleanly and parse_source_license omits absent licenses."""
    local_dir = tmp_path / "Qwen4-35B-A3B"
    local_dir.mkdir()
    (local_dir / "config.json").write_text(json.dumps({"_name_or_path": "/mnt/fast/models/Qwen4-35B-A3B"}), encoding="utf-8")
    assert infer_base_model(local_dir) == "Qwen4-35B-A3B"
    assert parse_source_license(local_dir) is None

    (local_dir / "config.json").write_text(json.dumps({"_name_or_path": "Qwen/Qwen4-35B-A3B"}), encoding="utf-8")
    assert infer_base_model(local_dir) == "Qwen/Qwen4-35B-A3B"

    (local_dir / "README.md").write_text("---\nlicense: \"mit\"\n---\n", encoding="utf-8")
    assert parse_source_license(local_dir) == "mit"
